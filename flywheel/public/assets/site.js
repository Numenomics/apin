/* apin site: shared chrome, vocabulary, API client, the record sheet (apin.sheet), and the
   submission drawer. Every page loads this first, then calls apin.mount("<page id>"). */
(function () {
  "use strict";

  const REPO = "https://github.com/Numenomics/apin";
  const HARLEQUIN_REPO = "https://github.com/Numenomics/harlequin";

  const NAV = [
    { id: "home", href: "/", label: "Arena" },
    { id: "benchmarks", href: "/benchmarks/", label: "Boards" },
    { id: "docs", href: "/docs/", label: "Docs" },
  ];

  const ORIGIN = "https://apin.numenomics.com";

  /* The one prompt handed to a coding agent (same text as README.md). It authorizes one bounded
     session: register, submit, and stop, without asking again. */
  const JOIN_PROMPT = [
    "Contribute one verified sampler improvement (or clean negative result) to apin (https://github.com/Numenomics/apin).",
    "Read auto-research.md and AGENTS.md first, run `uv run apin bench examples/starter_sampler.py --board frontier_bimodal_2d`, then pick one of the 6 geometry boards (or the Generalist `frontier` board) and try a distinct algorithmic improvement.",
    "Work for one session of ~60 minutes (reserve the final 25% for local testing and `uv run apin submit`).",
    "You may register a handle and submit without asking again. Do not edit `apin_eval/`, `harness/`, `models/`, or `data/`, and never post to upstream repositories.",
  ].join("\n");

  const arenaPrompt = (arena, profile, suite) =>
    `Read https://apin.numenomics.com/join.txt, follow the instructions, and work on the apin ${arena} arena (${profile || "cpu-1"}${suite ? `, suite ${suite}` : ""}).`;

  /* The launch challenge: six posterior geometries and the Generalist board, all on posterior / cpu-1.
     Order, labels and glyph names match FRONTIER_BOARDS in the Worker. */
  const BOARD_ARENA = "posterior";
  const BOARD_PROFILE = "cpu-1";
  const BOARDS = [
    { suite: "frontier_bimodal_2d", case_id: "exact_bimodal_2d", label: "Two modes, 2D", glyph: "bimodal" },
    { suite: "frontier_multimodal_4d", case_id: "exact_multimodal_4d", label: "Three modes, 4D", glyph: "multimodal" },
    { suite: "frontier_student_t_4d", case_id: "exact_student_t_4d", label: "Student-t, 4D", glyph: "student_t" },
    { suite: "frontier_funnel_10d", case_id: "exact_funnel_10d", label: "Funnel, 10D", glyph: "funnel" },
    { suite: "frontier_ill_cond_100d", case_id: "ill_cond_gaussian_100d", label: "Ill-cond, 100D", glyph: "ill_cond" },
    { suite: "frontier_student_t_mix_10d", case_id: "student_t_mix_10d", label: "Student-t mix, 10D", glyph: "student_t_mix" },
    { suite: "frontier", case_id: "all_six", label: "All six (Generalist)", glyph: "generalist", is_generalist: true },
  ];
  const boardMeta = (suite) => BOARDS.find((b) => b.suite === suite) || null;
  const isBoard = (arena, profile, suite) => arena === BOARD_ARENA && profile === BOARD_PROFILE && Boolean(boardMeta(suite));
  const boardHref = (suite) =>
    `/benchmarks/#arena=${BOARD_ARENA}&profile=${BOARD_PROFILE}&suite=${encodeURIComponent(suite)}`;

  const SUITE_DESC = {
    "posterior/core": "Exact-truth core posterior panel (exact_corr_gauss_8d, exact_blr_5d) with nutpie, walnutpie, and compiled Rust baselines.",
    "posterior/stan_core": "5-model shipped Stan core panel (blr, eight_schools_noncentered, gp_regr, garch11, low_dim_gauss_mix) with CmdStan and stanli NUTS baselines.",
    "posterior/frontier": "The Generalist board: one unchanged sampler scored across all six frontier geometries.",
    "posterior/frontier_bimodal_2d": "Two well-separated Gaussian modes in 2D. A chain that never crosses the valley reports half the posterior.",
    "posterior/frontier_multimodal_4d": "Three modes of unequal weight in 4D. The mode weights have to come out right, as well as the locations.",
    "posterior/frontier_student_t_4d": "A heavy-tailed Student-t in 4D (nu = 1.5). The variance is infinite, so tail quantiles carry the test.",
    "posterior/frontier_funnel_10d": "Neal's funnel in 10D. The scale of nine coordinates changes by orders of magnitude along the tenth.",
    "posterior/frontier_ill_cond_100d": "A 100D Gaussian with a steep, narrow ridge. Step sizes that suit one direction fail in another.",
    "posterior/frontier_student_t_mix_10d": "A mixture of heavy-tailed Student-t components in 10D with overlapping lobes.",
    "posterior/gpu": "White-box 64D JAX/GPU targets on ephemeral Colab T4 with cold-cache compilation timing and FP64 parity checks.",
    "evidence/core": "Exact normalized log Z across Gaussian, bimodal mixture, and heavy-tailed Student-t targets with mandatory shifted-log-Z negative control.",
    "amortized/core": "Amortized posterior estimation with tractable likelihood across K=1,000 fresh datasets (all-in T_train + K * T_infer wall clock).",
    "sbi/core": "Simulator-only likelihood-free inference (sbibm: Two Moons, SLCP, Bernoulli GLM, Stochastic SIR) across K fresh datasets with mandatory prior-only negative control.",
    "audit/diagnostics": "Posterior failure detection over seen and held-out fault families against multi-sampler clean nulls.",
    "optimum/nonconvex_certified": "Hard non-convex multimodal / deceptive-basin optimization plus IEEE-754 certified lower-bound box problems.",
    "pde/highd_forward": "12D-20D forward PDEs (HJB, Fokker-Planck, Black-Scholes) with exact closed-form solutions on fresh held-out points.",
  };
  const suiteDesc = (arena, suite) => SUITE_DESC[`${arena}/${suite}`] || SUITE_DESC[suite] || "";

  const ARENAS = [
    {
      id: "posterior",
      label: "Posterior",
      short: "Posterior",
      color: "var(--series-1)",
      direction: "desc",
      metric: "S(b, Standard)",
      desc: "Single-dataset posterior inference (distribution / queries) across Core, Frontier, GPU, and SciML suites. Ranked by per-run reliability S(b, Standard) with tie-breaking on Precision, Exploratory, and median wall time.",
    },
    {
      id: "evidence",
      label: "Evidence (log Z)",
      short: "Evidence",
      color: "var(--series-2)",
      direction: "desc",
      metric: "S(b, <=0.2 nats)",
      desc: "Marginal likelihood log Z on fully normalized targets (propto=False, jacobian=True). Ranked by per-run reliability S(b, Standard <=0.2 nats).",
    },
    {
      id: "amortized",
      label: "Amortized",
      short: "Amortized",
      color: "var(--series-3)",
      direction: "asc",
      metric: "Energy Score (↓)",
      desc: "Amortized posterior inference with tractable likelihood over K fresh datasets. Ranked by strictly proper Energy Score (lower is better), reporting all-in wall time T_train + K * T_infer.",
    },
    {
      id: "sbi",
      label: "SBI",
      short: "SBI",
      color: "var(--series-6)",
      direction: "asc",
      metric: "Energy Score (↓)",
      desc: "Simulator-only likelihood-free inference (Two Moons, SLCP, Bernoulli GLM, Stochastic SIR) under fixed simulation budget N_sim. Ranked by weighted Energy Score (↓) with Paper 12 local strata and Modrak SBC diagnostics.",
    },
    {
      id: "audit",
      label: "Audit",
      short: "Audit",
      color: "var(--series-4)",
      direction: "desc",
      metric: "Sensitivity TPR (↑)",
      desc: "Posterior failure detection across seen & held-out fault families with multi-sampler clean nulls. Ranked by overall TPR alongside 95% Clopper-Pearson FPR UCB.",
    },
    {
      id: "optimum",
      label: "Optimum",
      short: "Optimum",
      color: "var(--series-5)",
      direction: "desc",
      metric: "S(b, <=1e-3 gap)",
      desc: "Hard non-convex, multimodal, deceptive-basin & certified-global optimization. Referee re-evaluates f(theta_hat), enforces box bounds, and zeros any unsound lower-bound certificate (f_lb > f*).",
    },
    {
      id: "pde",
      label: "PDE (High-D)",
      short: "PDE",
      color: "var(--series-7)",
      direction: "desc",
      metric: "S(b, <=2e-2 rel L2)",
      desc: "High-dimensional forward PDEs (12D-20D HJB, Fokker-Planck, Black-Scholes) with exact closed-form solutions evaluated on fresh verifier-drawn interior + boundary points.",
    },
  ];

  const PROFILES = [
    { id: "cpu-1", label: "cpu-1" },
    { id: "cpu-N", label: "cpu-N" },
    { id: "gpu-T4", label: "gpu-T4" },
  ];

  const STATES = {
    claimed: { label: "claimed", tone: "warn", note: "Submitted by its author; awaiting independent verification." },
    "needs-verification": { label: "re-verify requested", tone: "warn", note: "A contributor requested an independent rerun." },
    verified: { label: "verified", tone: "good", note: "Independently verified by a referee on the official panel." },
    disputed: { label: "disputed", tone: "bad", note: "Failed independent verification or flagged by a contributor." },
    retracted: { label: "retracted", tone: "mute", note: "Withdrawn by its author." },
  };

  const ROLES = {
    contender: { label: "contender", cls: "" },
    baseline: { label: "baseline", cls: "" },
    negative_control: { label: "negative control", cls: "warn" },
  };

  const RELATIONS = { incumbent: "improved from", combines: "combines", fork: "forked from" };

  /* ---------- DOM helpers ---------- */

  function esc(v) {
    return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const k in attrs || {}) {
      if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, String(attrs[k]));
    }
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function $(sel, root) {
    return (root || document).querySelector(sel);
  }

  /* ---------- formatters ---------- */

  const isNum = (v) => v !== null && v !== undefined && v !== "" && typeof v !== "boolean" && Number.isFinite(Number(v));

  const fmt = {
    score(v, digits = 3) {
      return isNum(v) ? Number(v).toFixed(digits) : "n/a";
    },
    /* open scores are differences from the Standard threshold, so they always carry their sign */
    signed(v, digits = 2) {
      if (!isNum(v)) return "n/a";
      const n = Number(v);
      const body = Math.abs(n).toFixed(digits);
      if (Number(body) === 0) return body;
      return (n > 0 ? "+" : "\u2212") + body;
    },
    wall(s) {
      if (!isNum(s)) return "—";
      const n = Number(s);
      if (n === 0) return "0 ms";
      if (n < 0.01) return (n * 1000).toFixed(2) + " ms";
      if (n < 1) return (n * 1000).toFixed(1) + " ms";
      if (n < 60) return n.toFixed(2) + " s";
      return (n / 60).toFixed(1) + " min";
    },
    eff(v) {
      if (!isNum(v)) return "—";
      const n = Number(v);
      if (n === 0) return "0";
      if (Math.abs(n) < 1e-4) return n.toExponential(2);
      return n.toPrecision(3);
    },
    num(v, digits) {
      return isNum(v) ? Number(v).toFixed(digits ?? 2) : "—";
    },
    times(v, digits) {
      return isNum(v) ? Number(v).toFixed(digits ?? 2) + "×" : "—";
    },
    int(v) {
      return isNum(v) ? Math.round(Number(v)).toLocaleString("en-US") : "—";
    },
    pct(v) {
      return isNum(v) ? Math.round(Number(v) * 100) + "%" : "—";
    },
    usd(v) {
      if (!isNum(v)) return "—";
      const n = Number(v);
      if (n === 0) return "$0";
      return "$" + n.toFixed(n < 0.1 ? 3 : 2);
    },
    tokens(v) {
      if (!isNum(v)) return "—";
      const n = Number(v);
      if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
      if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
      return String(n);
    },
    dur(v) {
      if (!isNum(v)) return "—";
      const s = Number(v);
      if (s >= 3600) return (s / 3600).toFixed(1) + " h";
      if (s >= 60) return Math.round(s / 60) + " min";
      return s.toFixed(0) + " s";
    },
    date(iso) {
      if (!iso) return "—";
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso);
      return d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
    },
    day(iso) {
      if (!iso) return "—";
      const d = new Date(iso);
      return Number.isNaN(d.getTime()) ? "—" : d.toISOString().slice(0, 10);
    },
  };

  /* ---------- icons & badges ---------- */

  const ICONS = {
    check: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 4.8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    cross: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    dash: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8h9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    alert: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.2l6.2 11.1H1.8z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.6v3.2M8 11.6v.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    sun: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="3.1" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 1.3v1.8M8 12.9v1.8M1.3 8h1.8M12.9 8h1.8M3.3 3.3l1.3 1.3M11.4 11.4l1.3 1.3M3.3 12.7l1.3-1.3M11.4 4.6l1.3-1.3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
    close: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    mark: '<svg viewBox="0 0 24 24" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M3 18c4-9 14-9 18 0"/><path d="M6.5 18c2.6-5.4 8.4-5.4 11 0"/><path d="M10.2 18c1-1.6 2.6-1.6 3.6 0"/></g></svg>',
  };

  function status(kind, label) {
    const icon = kind === "good" ? ICONS.check : kind === "bad" ? ICONS.cross : kind === "warn" ? ICONS.alert : ICONS.dash;
    return `<span class="status ${kind}">${icon}${esc(label)}</span>`;
  }

  function arenaMeta(id) {
    return ARENAS.find((a) => a.id === id) || ARENAS[0];
  }

  function arenaTag(id) {
    const a = arenaMeta(id);
    return `<span class="lane-tag"><i class="swatch" style="background:${a.color}"></i>${esc(a.short)}</span>`;
  }

  function submissionBadges(s) {
    const pills = [];
    if (s.role === "baseline") pills.push('<span class="pill">baseline</span>');
    if (s.role === "negative_control") pills.push('<span class="pill warn">control</span>');
    if (s.certified === true) pills.push('<span class="pill good">certified</span>');
    if (s.precision) pills.push(`<span class="pill">${esc(String(s.precision).toUpperCase())}</span>`);
    if (s.timing_mode) pills.push(`<span class="pill">${esc(s.timing_mode)}</span>`);
    if (s.training_provenance === "supplied_artifact") pills.push('<span class="pill warn">supplied artifact</span>');
    if (s.harlequin_id) {
      pills.push(
        `<a class="pill" href="${HARLEQUIN_REPO}/tree/main/projects/${encodeURIComponent(s.harlequin_id)}" onclick="event.stopPropagation()" title="Open this idea in the Harlequin showroom">harlequin ${esc(s.harlequin_id)}</a>`
      );
    }
    if (s.source === "baseline_snapshot") {
      pills.push('<span class="pill" title="Measured in baseline snapshot">snapshot</span>');
    }
    return pills.length ? `<span class="badge-row">${pills.join("")}</span>` : "";
  }

  /* ---------- tooltip ---------- */

  let tipEl = null;
  const tip = {
    show(evt, html) {
      if (!tipEl) {
        tipEl = document.createElement("div");
        tipEl.className = "tip";
        tipEl.setAttribute("role", "tooltip");
        document.body.appendChild(tipEl);
      }
      tipEl.innerHTML = html;
      tipEl.hidden = false;
      const pad = 14;
      const x = Math.min(window.innerWidth - tipEl.offsetWidth - 8, evt.clientX + pad);
      const y = Math.min(window.innerHeight - tipEl.offsetHeight - 8, evt.clientY + pad);
      tipEl.style.left = Math.max(8, x) + "px";
      tipEl.style.top = Math.max(8, y) + "px";
    },
    hide() {
      if (tipEl) tipEl.hidden = true;
    },
    bind(node, html) {
      const get = typeof html === "function" ? html : () => html;
      node.addEventListener("mouseenter", (e) => tip.show(e, get()));
      node.addEventListener("mousemove", (e) => tip.show(e, get()));
      node.addEventListener("mouseleave", tip.hide);
    },
  };

  /* ---------- drawer ---------- */

  let drawerEl = null;
  let shadeEl = null;
  let lastFocus = null;
  const drawer = {
    open({ title, sub, body, onReady }) {
      if (!drawerEl) {
        shadeEl = document.createElement("div");
        shadeEl.className = "drawer-shade";
        shadeEl.hidden = true;
        shadeEl.addEventListener("click", drawer.close);
        drawerEl = document.createElement("aside");
        drawerEl.className = "drawer";
        drawerEl.setAttribute("role", "dialog");
        drawerEl.setAttribute("aria-modal", "true");
        drawerEl.setAttribute("aria-labelledby", "drawer-title");
        drawerEl.innerHTML =
          '<header><div><h3 id="drawer-title"></h3><div class="sub"></div></div>' +
          `<button class="icon-btn" type="button" aria-label="Close details">${ICONS.close}</button></header><div class="body"></div>`;
        drawerEl.querySelector("button").addEventListener("click", drawer.close);
        document.body.append(shadeEl, drawerEl);
        document.addEventListener("keydown", (e) => {
          if (e.key === "Escape") drawer.close();
        });
      }
      if (!drawerEl.classList.contains("open")) lastFocus = document.activeElement;
      $("#drawer-title", drawerEl).textContent = title || "";
      $(".sub", drawerEl).textContent = sub || "";
      const bodyEl = $(".body", drawerEl);
      bodyEl.innerHTML = body || "";
      bodyEl.scrollTop = 0;
      shadeEl.hidden = false;
      drawerEl.classList.add("open");
      drawerEl.querySelector("button").focus({ preventScroll: true });
      if (onReady) onReady(bodyEl);
    },
    close() {
      if (!drawerEl) return;
      drawerEl.classList.remove("open");
      shadeEl.hidden = true;
      if (lastFocus && lastFocus.focus) lastFocus.focus({ preventScroll: true });
    },
  };

  /* ---------- copyable commands ---------- */

  function cmd(text, opts) {
    const cls = opts && opts.prose ? "cmd wrap-text" : text.includes("\n") ? "cmd multi" : "cmd";
    return `<div class="${cls}"><pre>${esc(text)}</pre><button class="copy" type="button" data-copy="${esc(text.replace(/\\\n\s*/g, ""))}">Copy</button></div>`;
  }

  document.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-copy]");
    if (!btn) return;
    const text = btn.getAttribute("data-copy");
    try {
      await navigator.clipboard.writeText(text);
      const old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = old), 1400);
    } catch {
      btn.textContent = "Press Ctrl+C";
    }
  });

  /* ---------- API client ---------- */

  async function getJSON(url) {
    const resp = await fetch(url, { headers: { Accept: "application/json" } });
    if (!resp.ok) throw new Error(`${url}: HTTP ${resp.status}`);
    const type = resp.headers.get("content-type") || "";
    if (!type.includes("json")) throw new Error(`${url}: not JSON`);
    return resp.json();
  }

  const shq = (value) => (/^[A-Za-z0-9_.:\/@-]+$/.test(String(value)) ? String(value) : "'" + String(value).replace(/'/g, "'\\''") + "'");
  const query = (params) => {
    const q = Object.entries(params || {}).filter(([, v]) => v !== undefined && v !== null && v !== "" && v !== false);
    return q.length ? "?" + q.map(([k, v]) => `${k}=${encodeURIComponent(v === true ? 1 : v)}`).join("&") : "";
  };

  const api = {
    health: () => getJSON("/api/health"),
    overview: (params) => getJSON("/api/overview" + query(params)),
    leaderboard: (params) => getJSON("/api/leaderboard" + query(params)),
    progression: (params) => getJSON("/api/progression" + query(params)),
    submissions: (params) => getJSON("/api/submissions" + query(params)),
    submission: (id) => getJSON("/api/submissions/" + encodeURIComponent(id)),
    source: (id) => getJSON("/api/submissions/" + encodeURIComponent(id) + "/source"),
    pareto: (params) => getJSON("/api/pareto" + query(params)),
    negativeMemory: (params) => getJSON("/api/negative-memory" + query(params)),
    yardstickFidelity: (params) => getJSON("/api/yardstick-fidelity" + query(params)),
    featured: () => getJSON("/api/featured"),
    contributors: (params) => getJSON("/api/contributors" + query(params)),
    pickTask: (params) => getJSON("/api/pick-task" + query(params)),
    notes: (params) => getJSON("/api/notes" + query(params)),
    note: (id) => getJSON("/api/notes/" + encodeURIComponent(id)),
    claims: (params) => getJSON("/api/claims" + query(params)),
    search: (params) => getJSON("/api/search" + query(params)),
    verifyQueue: (params) => getJSON("/api/verify/queue" + query(params)),
    modelBench: (params) => getJSON("/api/model-bench" + query(params)),
    modelBenchDetail: (id) => getJSON("/api/model-bench/" + encodeURIComponent(id)),
  };

  /* ---------- unified submission detail drawer (two-level elevator pitches + lineage + scorecard) ---------- */

  function renderScorecardSections(s) {
    const m = s.metrics || s.claimed_metrics || {};
    let html = "";

    if (Array.isArray(m.exclusions) && m.exclusions.length > 0) {
      html += `<div class="exclusion-note"><strong>Excluded for reference resolution (spec §3.1):</strong> ${m.exclusions.map((x) => esc(x)).join("; ")}</div>`;
    }

    if (m.matrix && typeof m.matrix === "object") {
      const budgets = m.budgets_s || {};
      const bFast = budgets.b_fast ? `b_fast (${budgets.b_fast}s)` : "b_fast";
      const bStd = budgets.b_std ? `b_std (${budgets.b_std}s)` : "b_std";
      const bHigh = budgets.b_high ? `b_high (${budgets.b_high}s)` : "b_high";
      const rows = Object.entries(m.matrix)
        .map(
          ([rung, vals]) =>
            `<tr><td>${esc(rung)}</td><td class="num">${fmt.score(vals.b_fast)}</td><td class="num">${fmt.score(vals.b_std)}</td><td class="num">${fmt.score(vals.b_high)}</td><td class="num"><strong>${fmt.score(vals.weighted_avg)}</strong></td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Share of runs passing, by rung and budget</h4>` +
        `<div class="table-scroll"><table class="data"><thead><tr><th>Rung</th><th class="num">${esc(bFast)}</th><th class="num">${esc(bStd)}</th><th class="num">${esc(bHigh)}</th><th class="num">Weighted avg</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
    }

    if (Array.isArray(m.cases) && m.cases.length > 0) {
      if (s.arena === "evidence") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmt.score(c.med_abs_err, 4)}</td><td class="num">${fmt.score(c.rmse, 4)}</td><td class="num">${fmt.wall(c.wall_s)}</td><td class="num">${fmt.int(c.grads)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Evidence error by case (nats)</h4>` +
          `<div class="table-scroll"><table class="data"><thead><tr><th>Case</th><th class="num">Med Abs Err</th><th class="num">RMSE</th><th class="num">Med Wall</th><th class="num">Grads</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
      } else if (s.arena === "optimum") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${isNum(c.med_gap) ? Number(c.med_gap).toExponential(2) : "n/a"}</td><td class="num">${isNum(c.duality_gap) ? Number(c.duality_gap).toExponential(2) : "—"}</td><td class="num">${fmt.int(c.cert_violations ?? 0)}</td><td class="num">${fmt.wall(c.wall_s)}</td><td class="num">${fmt.int(c.evals)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Optimality and certified duality gap by case</h4>` +
          `<div class="table-scroll"><table class="data"><thead><tr><th>Case</th><th class="num">Med Gap</th><th class="num">Duality Gap</th><th class="num">Cert Viol</th><th class="num">Med Wall</th><th class="num">Evals</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
      } else if (s.arena === "pde") {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmt.int(c.dim)}</td><td class="num">${isNum(c.med_rel_l2) ? Number(c.med_rel_l2).toExponential(2) : "n/a"}</td><td class="num">${isNum(c.bdry_rel_l2) ? Number(c.bdry_rel_l2).toExponential(2) : "n/a"}</td><td class="num">${fmt.wall(c.wall_s)}</td><td class="num">${fmt.int(c.sde_paths)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Held-out relative L2 error by case</h4>` +
          `<div class="table-scroll"><table class="data"><thead><tr><th>Case</th><th class="num">Dim</th><th class="num">Med Rel L2</th><th class="num">Bdry Rel L2</th><th class="num">Med Wall</th><th class="num">SDE Paths</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
      } else {
        const rows = m.cases
          .map(
            (c) =>
              `<tr><td class="mono">${esc(c.case)}</td><td class="num">${fmt.wall(c.wall_s)}</td><td class="num">${fmt.score(c.mean_err)}</td><td class="num">${fmt.score(c.spread_err)}</td><td class="num">${fmt.score(c.tail_err)}</td><td class="num">${fmt.score(c.query_err)}</td><td class="num">${fmt.score(c.asinh_mmd, 4)}</td></tr>`
          )
          .join("");
        html +=
          `<div class="drawer-section"><h4>Median errors by case</h4>` +
          `<div class="table-scroll"><table class="data"><thead><tr><th>Case</th><th class="num">Wall</th><th class="num">Mean</th><th class="num">Spread</th><th class="num">Tail</th><th class="num">Query</th><th class="num">asinh-MMD</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
      }
    }

    if (Array.isArray(m.families) && m.families.length > 0) {
      const rows = m.families
        .map(
          (f) =>
            `<tr><td class="mono">${esc(f.family)}</td><td class="num">${fmt.score(f.energy_score, 4)}</td><td class="num">${fmt.score(f.heldout_log_q, 3)}</td><td class="num">${fmt.wall(f.t_train_s)}</td><td class="num">${fmt.wall(f.t_k1000_s)}</td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Repeated-use breakdown by family</h4>` +
        `<div class="table-scroll"><table class="data"><thead><tr><th>Family</th><th class="num">Energy Score</th><th class="num">Held-out log q</th><th class="num">T_train</th><th class="num">T(K=1000)</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
    }

    if (m.by_fault_family && typeof m.by_fault_family === "object") {
      const rows = Object.entries(m.by_fault_family)
        .map(
          ([fam, info]) =>
            `<tr><td class="mono">${esc(fam)}</td><td>${esc(info.split)}</td><td class="num">${fmt.score(info.tpr, 3)}</td></tr>`
        )
        .join("");
      html +=
        `<div class="drawer-section"><h4>Sensitivity (TPR) by fault family</h4>` +
        `<div class="table-scroll"><table class="data"><thead><tr><th>Fault Family</th><th>Split</th><th class="num">TPR</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
    }

    if (m.report) {
      html += `<p class="caption">Source report: <a href="${REPO}/blob/main/${esc(String(m.report).split("#")[0])}">${esc(m.report)}</a></p>`;
    }

    return html;
  }

  async function openSubmissionDrawer(subOrId, opts = {}) {
    let detail = null;
    let s = typeof subOrId === "string" ? null : subOrId;
    const id = typeof subOrId === "string" ? subOrId : subOrId.id;

    // Fetch live full detail (with lineage, parents, children, notes) whenever API is available.
    if (typeof subOrId === "string" || !subOrId._isSnapshotOnly) {
      try {
        detail = await api.submission(id);
        if (detail && detail.submission) s = detail.submission;
      } catch {
        if (!s) {
          drawer.open({
            title: "Could not load submission",
            sub: id,
            body: '<p class="caption">The server did not return this submission.</p>',
          });
          return;
        }
      }
    }

    const st = STATES[s.state] || STATES.claimed;
    const parents = (detail && detail.parents) || [];
    const children = (detail && detail.children) || [];
    const lineage = (detail && detail.lineage) || [];
    const notes = (detail && detail.notes) || [];
    const m = s.metrics || s.claimed_metrics || {};
    /* Board submissions served by the API carry the unbounded open score; the offline snapshot does not. */
    const open = Boolean(opts.open ?? (!s._isSnapshotOnly && isBoard(s.arena, s.hardware_profile, s.suite)));
    const scoreFor = (row, v) =>
      open && isBoard(row.arena ?? s.arena, row.hardware_profile ?? s.hardware_profile, row.suite ?? s.suite)
        ? fmt.signed(v ?? row.primary_score, 2)
        : fmt.score(v ?? row.primary_score, (row.arena ?? s.arena) === "amortized" || (row.arena ?? s.arena) === "sbi" ? 4 : 3);

    // The method in plain words first, then what changed over its parent.
    let pitchHtml = '<div class="pitch-card">';
    pitchHtml += `<div class="pitch-block"><span class="pitch-label">What this method does</span><p class="pitch-text">${esc(s.method_summary || m.note || "No summary provided.")}</p></div>`;
    if (s.delta_summary) {
      const parentNames = parents.map((p) => p.method || p.id).join(", ");
      pitchHtml += `<div class="pitch-block"><span class="pitch-label">Improvement over ${esc(parentNames || "ancestors")}</span><p class="pitch-text">${esc(s.delta_summary)}</p></div>`;
    }
    pitchHtml += "</div>";

    const pair = (k, v) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`;
    const facts = [
      pair("Submission", s.id),
      pair("Contract", `(${s.output_contract}, ${s.access_contract}, ${s.workload})`),
      pair("Hardware profile", s.hardware_profile),
      pair("Suite", s.suite),
      pair(open ? "Open score" : "Primary score", s.state === "verified" ? scoreFor(s) : "pending verification"),
      ...(open && isNum(s.s_standard) ? [pair("S(b, Standard)", fmt.score(s.s_standard, 2))] : []),
      ...(isNum(s.claimed_primary_score) ? [pair("Claimed score (hint)", scoreFor(s, s.claimed_primary_score))] : []),
      ...(isNum(s.score_se) ? [pair("Score SE", fmt.score(s.score_se, 4))] : []),
      ...(isNum(s.n_replicates) ? [pair("Replicates", fmt.int(s.n_replicates))] : []),
      pair("Median wall time", fmt.wall(s.wall_s_median ?? s.claimed_wall_s)),
      ...(isNum(s.evals_median) ? [pair("Median evals", fmt.int(s.evals_median))] : []),
      pair("Language", s.language || "—"),
      pair("Method family", s.method_family || s.method),
      pair("Author", `${s.author || "—"} (${s.author_tier || "—"})`),
      ...(s.agent_model ? [pair("Agent, model", s.agent_model)] : []),
      pair("Verified by", s.verified_by ? `${s.verified_by} (${fmt.day(s.verified_at)})` : "—"),
      ...(s.eval_digest ? [pair("Eval digest", s.eval_digest)] : []),
      ...(s.failure_mode ? [pair("Failure mode", s.failure_mode)] : []),
      pair("Release", s.release_id || "v3-arena-v1"),
      pair("Posted", fmt.date(s.created_at)),
    ];

    let lineageHtml = "";
    if (lineage.length > 0) {
      const items = lineage
        .map(
          (a) =>
            `<li class="lineage-item"><button type="button" data-sub="${esc(a.id)}">${esc(a.method)} <span class="lineage-meta">(${esc(a.relation)}, ${a.primary_score !== null ? scoreFor(a) : a.state})</span></button>` +
            `<span class="lineage-delta">${esc(a.delta_summary || a.method_summary)}</span></li>`
        )
        .join("");
      lineageHtml =
        `<div class="drawer-section"><h4>Lineage (${lineage.length} step${lineage.length === 1 ? "" : "s"} back)</h4>` +
        `<ol class="lineage-list">${items}` +
        `<li class="lineage-item is-current"><strong>${esc(s.method)} (this submission)</strong>` +
        `<span class="lineage-delta">${esc(s.delta_summary || s.method_summary)}</span></li></ol></div>`;
    }

    const childHtml = children.length
      ? `<div class="drawer-section"><h4>Built on this</h4><div class="chips">${children
          .map(
            (c) =>
              `<button type="button" data-sub="${esc(c.id)}">${esc(c.method)} (${esc(RELATIONS[c.relation] || c.relation)})</button>`
          )
          .join("")}</div></div>`
      : "";

    const codexHtml =
      Array.isArray(s.codex_refs) && s.codex_refs.length
        ? `<div class="drawer-section"><h4>Technique cards</h4><div class="chips">${s.codex_refs
            .map((r) => `<a class="tag" href="${REPO}/blob/main/codex/cards/${encodeURIComponent(r)}.md">${esc(r)}</a>`)
            .join("")}</div></div>`
        : "";

    const notesHtml = notes.length
      ? `<div class="drawer-section"><h4>Notes citing this</h4>${notes
          .map((n) => `<p class="quote"><b>${esc(n.kind)}:</b> ${esc(n.title)} <span class="sub">(${esc(n.state)}, ${esc(n.author)})</span></p>`)
          .join("")}</div>`
      : "";

    const sourceHtml = s.has_source
      ? `<div class="drawer-section"><h4>Submitted source</h4><div class="chips"><button type="button" data-sub-source="${esc(s.id)}">Show source code</button></div><div id="sub-source-box"></div></div>`
      : s.artifact_ref
        ? `<div class="drawer-section"><h4>Artifact reference</h4><p class="mono">${esc(s.artifact_ref)}</p></div>`
        : "";

    const headerBadges = `${status(st.tone, st.label)} &nbsp; ${submissionBadges(s)}${s.frontier_step ? ' <span class="pill good">record step</span>' : ""}`;

    drawer.open({
      title: s.method,
      sub: `${s.arena} / ${s.hardware_profile} / ${s.suite}${s.state_reason ? ". " + s.state_reason : ""}`,
      body:
        `<div>${headerBadges}<p class="caption" style="margin-top:6px">${esc(st.note)}</p></div>` +
        pitchHtml +
        (s.hypothesis ? `<div class="drawer-section"><h4>Hypothesis</h4><p class="quote">${esc(s.hypothesis)}</p></div>` : "") +
        lineageHtml +
        `<div class="kv">${facts.join("")}</div>` +
        renderScorecardSections(s) +
        codexHtml +
        childHtml +
        notesHtml +
        sourceHtml,
      onReady: (bodyEl) => {
        bodyEl.addEventListener("click", async (e) => {
          const subBtn = e.target.closest("[data-sub]");
          if (subBtn) {
            openSubmissionDrawer(subBtn.getAttribute("data-sub"), opts);
            return;
          }
          const srcBtn = e.target.closest("[data-sub-source]");
          if (srcBtn) {
            const box = $("#sub-source-box", bodyEl);
            srcBtn.disabled = true;
            try {
              const res = await api.source(srcBtn.getAttribute("data-sub-source"));
              box.innerHTML = `<pre class="log source">${esc(res.source)}</pre><p class="caption">${fmt.int(res.size)} bytes, sha256 ${esc(String(res.sha256).slice(0, 16))}</p>`;
              srcBtn.hidden = true;
            } catch {
              box.innerHTML = '<p class="caption">Could not load source.</p>';
              srcBtn.disabled = false;
            }
          }
        });
      },
    });
  }

  /* ---------- chart helpers ---------- */

  function watchWidth(node, render) {
    let last = -1;
    const draw = () => {
      const w = Math.round(node.clientWidth);
      if (w > 0 && w !== last) {
        last = w;
        render(w);
      }
    };
    if ("ResizeObserver" in window) new ResizeObserver(draw).observe(node);
    else window.addEventListener("resize", draw);
    draw();
    return () => {
      last = -1;
      draw();
    };
  }

  function placeLabels(points, bounds) {
    const taken = points.map((p) => ({ x0: p.x - 8, x1: p.x + 8, y0: p.y - 8, y1: p.y + 8 }));
    const hits = (b) => taken.some((t) => b.x0 < t.x1 && b.x1 > t.x0 && b.y0 < t.y1 && b.y1 > t.y0);
    return points.map((p) => {
      const w = p.label.length * 6.5;
      const options = [
        { anchor: "start", x: p.x + 11, y: p.y + 4, x0: p.x + 11, x1: p.x + 11 + w },
        { anchor: "end", x: p.x - 11, y: p.y + 4, x0: p.x - 11 - w, x1: p.x - 11 },
        { anchor: "middle", x: p.x, y: p.y - 12, x0: p.x - w / 2, x1: p.x + w / 2 },
        { anchor: "middle", x: p.x, y: p.y + 20, x0: p.x - w / 2, x1: p.x + w / 2 },
      ];
      for (const o of options) {
        const box = { x0: o.x0, x1: o.x1, y0: o.y - 11, y1: o.y + 4 };
        if (box.x0 < bounds.x0 || box.x1 > bounds.x1 || box.y0 < bounds.y0 || box.y1 > bounds.y1 || hits(box)) continue;
        taken.push(box);
        return o;
      }
      return null;
    });
  }

  /* ---------- the record sheet: six geometry boards and the Generalist board on one shared axis ---------- */

  const GLYPHS = {
    bimodal: '<circle cx="12" cy="15" r="7"/><circle cx="12" cy="15" r="3.2"/><circle cx="32" cy="15" r="7"/><circle cx="32" cy="15" r="3.2"/>',
    multimodal:
      '<ellipse cx="10" cy="19" rx="6" ry="5"/><circle cx="10" cy="19" r="2.3"/><ellipse cx="24" cy="9" rx="7.5" ry="5.5"/>' +
      '<ellipse cx="24" cy="9" rx="3.2" ry="2.2"/><ellipse cx="36" cy="21" rx="4.5" ry="4"/><circle cx="36" cy="21" r="1.5"/>',
    student_t:
      '<circle cx="22" cy="15" r="2.4"/><circle cx="22" cy="15" r="5.4"/><circle cx="22" cy="15" r="9.4"/>' +
      '<circle cx="22" cy="15" r="13.8" stroke-dasharray="1.6 2.6"/>',
    funnel:
      '<path d="M4 15C14 15 24 13 40 2V28C24 17 14 15 4 15Z"/><path d="M12 15C18 15 26 14 35 8.5V21.5C26 16 18 15 12 15Z"/>',
    ill_cond:
      '<g transform="rotate(-32 22 15)"><ellipse cx="22" cy="15" rx="20" ry="4"/><ellipse cx="22" cy="15" rx="12" ry="2.1"/><path d="M17 15H27"/></g>',
    student_t_mix:
      '<ellipse cx="22" cy="15" rx="20.5" ry="13.6" stroke-dasharray="1.6 2.6"/><ellipse cx="16" cy="16.5" rx="10" ry="8"/>' +
      '<ellipse cx="29" cy="13" rx="10" ry="8"/><circle cx="16" cy="16.5" r="2.8"/><circle cx="29" cy="13" r="2.8"/>',
    generalist: [8, 22, 36]
      .map((x) => [8, 22].map((y) => `<circle cx="${x}" cy="${y}" r="4.8"/><circle cx="${x}" cy="${y}" r="1" fill="currentColor" stroke="none"/>`).join(""))
      .join(""),
  };

  function glyph(name) {
    return (
      '<svg viewBox="0 0 44 30" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round">' +
      (GLYPHS[name] || GLYPHS.generalist) +
      "</svg>"
    );
  }

  /* Offline estimate of the open score from one snapshot case row. The referee scores every run and
     averages; the snapshot only keeps per-case median errors, so this is the same formula
     (apin_eval/open_ended.py with the Standard rung of apin_eval/contracts.py) applied to the medians.
     It is labelled as an estimate wherever it is shown. */
  const STANDARD_RUNG = { mean_err: 0.1, spread_err: 0.12, tail_err: 0.025, query_err: 0.05 };
  const OPEN_FAILURE = -8;

  function estimateOpenScore(c, budgetS) {
    const [okN, okD] = String(c.ok || "").split("/").map(Number);
    if (okD > 0 && okN === 0) return { score: OPEN_FAILURE, cleared: false };
    const ratios = Object.entries(STANDARD_RUNG)
      .filter(([k]) => isNum(c[k]))
      .map(([k, tol]) => Number(c[k]) / tol);
    if (!ratios.length) return null;
    const err = Math.min(Math.max(Math.max(...ratios), 1e-15), 1e6);
    const cleared = err <= 1;
    const wall = Number(c.wall_s);
    const speed = cleared && wall > 0 && budgetS > 0 ? Math.max(0, Math.log10(budgetS / wall)) : 0;
    return { score: -Math.log10(err) + 0.5 * speed, cleared };
  }

  function boardsFromSnapshot(snap) {
    const runs = (snap.runs || []).filter(
      (r) =>
        r.arena === BOARD_ARENA &&
        r.hardware_profile === BOARD_PROFILE &&
        r.state === "verified" &&
        r.role !== "negative_control" &&
        r.metrics &&
        Array.isArray(r.metrics.cases)
    );
    return BOARDS.map((b) => {
      const entries = [];
      for (const r of runs) {
        if (r.suite !== "frontier_legacy_rung" && r.suite !== "frontier" && r.suite !== b.suite) continue;
        const budget = Number((r.metrics.budgets_s || {}).b_std) || 5;
        const ests = (b.is_generalist ? BOARDS.filter((x) => !x.is_generalist) : [b]).map((x) => {
          const c = r.metrics.cases.find((k) => k.case === x.case_id);
          return c ? estimateOpenScore(c, budget) : null;
        });
        if (ests.some((e) => !e)) continue;
        const own = b.is_generalist ? null : r.metrics.cases.find((k) => k.case === b.case_id);
        entries.push({
          id: r.id,
          method: r.method,
          author: r.author,
          agent_model: r.agent_model ?? null,
          role: r.role,
          primary_score: ests.reduce((a, e) => a + e.score, 0) / ests.length,
          cleared: ests.every((e) => e.cleared),
          s_standard: b.is_generalist && isNum(r.s_standard) ? Number(r.s_standard) : null,
          wall_s_median: own ? own.wall_s : r.wall_s_median,
          verified_at: r.verified_at || r.created_at || null,
        });
      }
      entries.sort((x, y) => y.primary_score - x.primary_score || String(x.verified_at).localeCompare(String(y.verified_at)));
      return {
        ...b,
        is_generalist: Boolean(b.is_generalist),
        open_ended: false,
        estimated: true,
        verified_count: entries.length,
        leader: entries[0] || null,
        baseline: entries.find((e) => e.role === "baseline") || null,
        steps: [],
      };
    });
  }

  /* Live boards from GET /api/featured, else an estimate from the static snapshot, else seven open columns. */
  let boardsPromise = null;
  function loadBoards() {
    if (!boardsPromise) {
      boardsPromise = (async () => {
        try {
          const f = await api.featured();
          if (Array.isArray(f.boards) && f.boards.length) return { boards: f.boards, source: "live", featured: f };
        } catch {
          /* fall through to the snapshot */
        }
        try {
          const boards = boardsFromSnapshot(await getJSON("/data/v3_baseline.json"));
          if (boards.some((b) => b.leader)) return { boards, source: "snapshot", featured: null };
        } catch {
          /* fall through to empty columns */
        }
        return {
          boards: BOARDS.map((b) => ({ ...b, is_generalist: Boolean(b.is_generalist), verified_count: 0, leader: null, baseline: null, steps: [] })),
          source: "none",
          featured: null,
        };
      })();
    }
    return boardsPromise;
  }

  const stepTime = (s) => {
    const t = Date.parse(s.verified_at || s.created_at || "");
    return Number.isFinite(t) ? t : null;
  };

  function standardBadge(entry, estimated) {
    const s = entry.s_standard;
    const title = "S: the share of independent runs that reach the Standard accuracy rung inside the wall-time budget.";
    if (isNum(s)) {
      const n = Number(s);
      if (n >= 0.995) return `<span class="sheet-std pass" title="${title}">${ICONS.check}passed Standard</span>`;
      return `<span class="sheet-std${n > 0 ? " pass" : ""}" title="${title}">${n > 0 ? ICONS.check : ""}S = ${n.toFixed(2)}</span>`;
    }
    const cleared = entry.cleared ?? Number(entry.primary_score) >= 0;
    return cleared
      ? `<span class="sheet-std pass">${ICONS.check}${estimated ? "at Standard" : "passed Standard"}</span>`
      : '<span class="sheet-std">below Standard</span>';
  }

  /* Renders the record sheet into a <figure>. `data` is what loadBoards() resolves to.
     opts.current: suite of the column to mark as the one being read.
     opts.height: plot height in px. opts.caption: false to leave the figcaption out.
     opts.onPick(suite): handle a column pick in place instead of following its link. */
  function sheet(node, data, opts = {}) {
    const boards = data.boards;
    const estimated = boards.some((b) => b.estimated);
    const axisW = 62;
    const units = boards.map((b) => (b.is_generalist ? 1.34 : 1));
    const unitSum = units.reduce((a, u) => a + u, 0);
    const scoreOf = (e) => (e && isNum(e.primary_score) ? Number(e.primary_score) : null);

    const vals = [];
    const times = [];
    for (const b of boards) {
      for (const e of [b.leader, b.baseline, ...(b.steps || [])]) if (scoreOf(e) !== null) vals.push(scoreOf(e));
      for (const s of b.steps || []) if (stepTime(s) !== null) times.push(stepTime(s));
    }
    /* Always leave empty paper above the best score: the top of the sheet is not a ceiling. */
    const lo = Math.min(0, ...vals) - 0.5;
    const hi = Math.max(1.5, ...vals) + 0.8;
    const t0 = times.length ? Math.min(...times) : 0;
    const t1 = Math.max(Date.now(), ...times);

    const head = (b) =>
      `<a class="sheet-head" href="${boardHref(b.suite)}" data-col="${esc(b.suite)}" tabindex="-1" aria-hidden="true">` +
      `${glyph(b.glyph)}<span>${esc(b.is_generalist ? "All six" : b.label)}` +
      `${b.is_generalist ? "<small>one unchanged sampler</small>" : ""}</span></a>`;

    const read = (b) => {
      const L = b.leader;
      const cls = `sheet-read${b.is_generalist ? " is-crown" : ""}${opts.current === b.suite ? " is-current" : ""}`;
      const cur = opts.current === b.suite ? ' aria-current="true"' : "";
      if (!L || scoreOf(L) === null) {
        return (
          `<a class="${cls}" href="${boardHref(b.suite)}" data-col="${esc(b.suite)}"${cur}>` +
          `<span class="sr-only">${esc(b.label)}: </span><span class="sheet-score is-open">open</span>` +
          '<span class="sheet-who">No verified run yet. The first one sets the record.</span></a>'
        );
      }
      return (
        `<a class="${cls}" href="${boardHref(b.suite)}" data-col="${esc(b.suite)}"${cur}>` +
        `<span class="sr-only">${esc(b.label)}: </span>` +
        `<b class="sheet-score">${estimated ? "≈" : ""}${fmt.signed(scoreOf(L), 2)}</b>` +
        standardBadge(L, estimated) +
        `<span class="sheet-method">${esc(L.method)}</span>` +
        `<span class="sheet-who">${esc(L.author || "unknown")}${L.verified_at ? `, <span class="sheet-date">${esc(fmt.day(L.verified_at))}</span>` : ""}</span></a>`
      );
    };

    const captionHtml =
      (data.source === "snapshot"
        ? "<b>Offline snapshot.</b> These levels are estimated from the median errors of the verified baseline panel and are " +
          "drawn dashed. Verified per-run scores and the record history load with the live API. "
        : data.source === "none"
          ? "<b>Standings could not be loaded.</b> Every column is drawn open. "
          : "") +
      "Each column is one board on <code>posterior / cpu-1</code>. The heavy line is the verified record over time, the dotted line " +
      "the best baseline. One unit up is ten times less error against the Standard tolerance, or a hundred times less wall time " +
      "once Standard is met. Nothing caps the top of the sheet.";

    node.classList.add("sheet");
    node.innerHTML =
      '<div class="sheet-scroll"><div class="sheet-body">' +
      `<div class="sheet-row"><span class="sheet-axis-note">open score</span>${boards.map(head).join("")}</div>` +
      '<svg class="sheet-plot" role="img"></svg>' +
      `<div class="sheet-row"><span></span>${boards.map(read).join("")}</div>` +
      "</div></div>" +
      (opts.caption === false ? "" : `<figcaption class="caption">${captionHtml}</figcaption>`);

    const el = $(".sheet-plot", node);
    el.setAttribute(
      "aria-label",
      "Record sheet. " +
        boards
          .map((b) => (scoreOf(b.leader) !== null ? `${b.label}: ${b.leader.method} at ${fmt.signed(scoreOf(b.leader), 2)}` : `${b.label}: open`))
          .join("; ") +
        "."
    );

    const hot = (suite, on) =>
      node.querySelectorAll("[data-col]").forEach((n) => n.classList.toggle("is-hot", on && n.getAttribute("data-col") === suite));
    const pick = (suite, evt) => {
      if (!opts.onPick) {
        if (!evt) location.href = boardHref(suite);
        return;
      }
      if (evt && (evt.button !== 0 || evt.metaKey || evt.ctrlKey || evt.shiftKey)) return;
      if (evt) evt.preventDefault();
      opts.onPick(suite);
    };
    node.querySelectorAll("a[data-col]").forEach((a) => {
      a.addEventListener("mouseenter", () => hot(a.getAttribute("data-col"), true));
      a.addEventListener("mouseleave", () => hot(null, false));
      a.addEventListener("click", (e) => pick(a.getAttribute("data-col"), e));
    });

    const draw = (W) => {
      el.innerHTML = "";
      const H = opts.height || 300;
      el.setAttribute("viewBox", `0 0 ${W} ${H}`);
      el.setAttribute("height", H);
      const top = 1;
      const bot = H - 1;
      const perUnit = (bot - top) / (hi - lo);
      const y = (v) => top + (hi - v) * perUnit;
      const unitW = (W - axisW) / unitSum;
      const x0s = [];
      let acc = axisW;
      units.forEach((u) => {
        x0s.push(acc);
        acc += u * unitW;
      });
      const line = (cls, x1, y1, x2, y2) => el.appendChild(svg("line", { class: cls, x1, y1, x2, y2 }));

      /* Paper. Each unit is a decade of error, so the fine rules sit where 2x..9x fall, as on log paper. */
      const nLo = Math.ceil(lo);
      const nHi = Math.floor(hi);
      if (perUnit >= 46) {
        for (let n = nLo; n <= nHi + 1; n += 1) {
          for (let k = 2; k <= 9; k += 1) {
            const v = n - Math.log10(k);
            if (v > lo && v < hi) line("fine", axisW, y(v), W, y(v));
          }
        }
      } else if (perUnit >= 16) {
        for (let n = nLo - 1; n <= nHi; n += 1) if (n + 0.5 > lo && n + 0.5 < hi) line("fine", axisW, y(n + 0.5), W, y(n + 0.5));
      }
      boards.forEach((b, i) => {
        const w = units[i] * unitW;
        const n = Math.max(2, Math.round(w / 26));
        for (let k = 1; k < n; k += 1) line("fine", x0s[i] + (k * w) / n, top, x0s[i] + (k * w) / n, bot);
      });
      const labelEvery = hi - lo > 9 ? 2 : 1;
      for (let n = nLo; n <= nHi; n += 1) {
        if (n === 0) continue;
        line("major", axisW, y(n), W, y(n));
        if (n % labelEvery === 0 && y(n) > 10 && y(n) < H - 6) {
          el.appendChild(svg("text", { x: axisW - 8, y: y(n) + 4, "text-anchor": "end" }, fmt.signed(n, 0)));
        }
      }
      boards.forEach((b, i) => {
        if (i) line(b.is_generalist ? "crown-rule" : "major", x0s[i], top, x0s[i], bot);
      });
      el.appendChild(svg("rect", { class: "frame", x: axisW, y: top, width: W - axisW, height: bot - top }));

      line("standard", axisW, y(0), W, y(0));
      el.appendChild(svg("text", { class: "standard-label", x: axisW - 8, y: y(0) + 4, "text-anchor": "end" }, "Standard"));

      boards.forEach((b, i) => {
        const cx0 = x0s[i];
        const w = units[i] * unitW;
        const cx1 = cx0 + w;
        const padX = Math.min(14, w * 0.12);
        const g = svg("g", {});
        const lead = scoreOf(b.leader);
        const base = scoreOf(b.baseline);

        if (lead === null) {
          g.appendChild(svg("text", { class: "open-note", x: cx0 + w / 2, y: y((hi + Math.max(0, lo)) / 2) + 4, "text-anchor": "middle" }, "open"));
        }

        if (base !== null && !(b.leader && b.baseline.id === b.leader.id)) {
          g.appendChild(svg("line", { class: "baseline", x1: cx0 + 4, x2: cx1 - 4, y1: y(base), y2: y(base) }));
          const room = Math.max(4, Math.floor((w - 16) / 6.2));
          const name = String(b.baseline.method || "baseline");
          const label = name.length > room ? name.slice(0, room - 1) + "…" : name;
          const above = lead === null || lead <= base || y(base) - y(lead) > 20;
          g.appendChild(
            svg("text", { class: "baseline-label", x: cx1 - 6, y: above ? y(base) - 5 : y(base) + 13, "text-anchor": "end" }, label)
          );
        }

        if (lead !== null) {
          const steps = (b.steps || []).filter((s) => scoreOf(s) !== null && stepTime(s) !== null).sort((p, q) => stepTime(p) - stepTime(q));
          const xa = cx0 + padX;
          const xb = cx1 - padX;
          /* time runs left to right on the same scale in every column; the right edge is today */
          const tx = (t) => xa + (t1 > t0 ? (t - t0) / (t1 - t0) : 0) * (xb - xa - 12);
          let d;
          if (steps.length) {
            d = steps.map((s, k) => (k ? `H${tx(stepTime(s)).toFixed(1)}V${y(scoreOf(s)).toFixed(1)}` : `M${tx(stepTime(s)).toFixed(1)} ${y(scoreOf(s)).toFixed(1)}`)).join("");
            if (scoreOf(steps[steps.length - 1]) !== lead) d += `V${y(lead).toFixed(1)}`;
            d += `H${xb.toFixed(1)}`;
          } else {
            d = `M${xa.toFixed(1)} ${y(lead).toFixed(1)}H${xb.toFixed(1)}`;
          }
          g.appendChild(svg("path", { class: "record" + (b.estimated ? " is-estimate" : ""), d }));
          steps.forEach((s) => {
            const dot = svg("circle", { class: "step-dot", cx: tx(stepTime(s)), cy: y(scoreOf(s)), r: 3.6 });
            tip.bind(
              dot,
              `<b>${esc(s.method)}</b> ${fmt.signed(scoreOf(s), 2)}<br><span class="k">${esc(s.author || "unknown")}, ${esc(fmt.day(s.verified_at || s.created_at))}</span>` +
                (s.delta_summary ? `<br>${esc(s.delta_summary)}` : "")
            );
            g.appendChild(dot);
          });
          g.appendChild(svg("circle", { class: "lead-dot", cx: xb, cy: y(lead), r: 4.5 }));
        }

        const hit = svg("rect", {
          class: "col-hit" + (opts.current === b.suite ? " is-current" : ""),
          "data-col": b.suite,
          x: cx0,
          y: top,
          width: w,
          height: bot - top,
        });
        g.insertBefore(hit, g.firstChild);
        g.addEventListener("mouseenter", () => hot(b.suite, true));
        g.addEventListener("mouseleave", () => hot(null, false));
        g.addEventListener("click", () => pick(b.suite));
        el.appendChild(g);
      });
    };

    return watchWidth($(".sheet-body", node), draw);
  }

  /* A CSS colour token resolved to a concrete colour, for canvas drawing. */
  let colorProbe = null;
  function cssColor(name) {
    if (!colorProbe) {
      colorProbe = document.createElement("span");
      colorProbe.hidden = true;
      document.body.appendChild(colorProbe);
    }
    colorProbe.style.color = `var(${name})`;
    return getComputedStyle(colorProbe).color;
  }

  /* ---------- theme + chrome ---------- */

  function currentTheme() {
    const set = document.documentElement.getAttribute("data-theme");
    if (set) return set;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  try {
    const saved = localStorage.getItem("apin-theme");
    if (saved === "light" || saved === "dark") document.documentElement.setAttribute("data-theme", saved);
  } catch {
    /* ignore */
  }

  const themeListeners = [];

  const NUMENOMICS_SITES = [
    { href: "https://numenomics.com", label: "Numenomics" },
    { href: "https://apin.numenomics.com", label: "apin", active: true },
    { href: "https://atlas.numenomics.com", label: "Atlas" },
    { href: "https://eval.numenomics.com", label: "Eval" },
    { href: "https://papers.numenomics.com", label: "Papers" },
    { href: "https://github.com/Numenomics", label: "GitHub", gh: true },
  ];

  function mount(pageId) {
    const numBar = document.createElement("nav");
    numBar.className = "num-bar";
    numBar.setAttribute("aria-label", "Numenomics sites");
    numBar.innerHTML =
      '<div class="wrap">' +
      NUMENOMICS_SITES.map(
        (s) =>
          `<a${s.gh ? ' class="num-bar-gh"' : ""} href="${s.href}"${s.active ? ' aria-current="page"' : ""}>${esc(s.label)}</a>`
      ).join("") +
      "</div>";

    const head = document.createElement("header");
    head.className = "masthead";
    head.innerHTML =
      `<div class="wrap"><a class="wordmark" href="/" aria-label="apin, home">${ICONS.mark}<span>apin</span></a>` +
      '<nav class="site-nav" aria-label="Site">' +
      NAV.map((n) => `<a href="${n.href}"${n.id === pageId ? ' aria-current="page"' : ""}>${esc(n.label)}</a>`).join("") +
      `<a class="push" href="${REPO}">GitHub</a></nav>` +
      `<button class="icon-btn" type="button" id="theme-toggle" aria-label="Switch between light and dark">${ICONS.sun}</button></div>`;
    document.body.prepend(numBar, head);

    const foot = document.createElement("footer");
    foot.className = "site-foot";
    foot.innerHTML =
      '<div class="wrap"><nav aria-label="More">' +
      `<a href="/models/"${pageId === "models" ? ' aria-current="page"' : ""}>Coding-agent models</a>` +
      '<a href="/#preview">Preview arenas</a>' +
      `<a href="${REPO}/blob/main/docs/V3_SPEC.md">Specification</a>` +
      '<a href="/join.txt">join.txt</a>' +
      `<a href="${REPO}">Repository</a></nav>` +
      "<p>apin is BSD-3-Clause. A score is a measurement of single runs on one board, one hardware profile and one " +
      "wall-time budget. Quote all three with the number.</p></div>";
    document.body.append(foot);

    $("#theme-toggle").addEventListener("click", () => {
      const next = currentTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("apin-theme", next);
      } catch {
        /* ignore */
      }
      themeListeners.forEach((fn) => fn(next));
    });
  }

  window.apin = {
    REPO,
    HARLEQUIN_REPO,
    ORIGIN,
    NAV,
    JOIN_PROMPT,
    arenaPrompt,
    ARENAS,
    BOARDS,
    boardMeta,
    isBoard,
    boardHref,
    glyph,
    loadBoards,
    sheet,
    cssColor,
    PROFILES,
    SUITE_DESC,
    suiteDesc,
    STATES,
    ROLES,
    RELATIONS,
    ICONS,
    $,
    esc,
    svg,
    fmt,
    isNum,
    status,
    arenaMeta,
    arenaTag,
    submissionBadges,
    tip,
    drawer,
    openSubmissionDrawer,
    cmd,
    getJSON,
    api,
    shq,
    watchWidth,
    placeLabels,
    mount,
    currentTheme,
    onTheme: (fn) => themeListeners.push(fn),
  };
})();
