(async function () {
  "use strict";
  const { $, BOARDS, flagship, esc, score, percent, viewKey, params, isOpen, archived, verified,
    beats, rank, groupBy, api, snapshot, table, switchButtons, metric, board } = window.apin;
  const descriptions = [
    "Estimate the mass of each of two equally weighted Gaussian modes centered at ±(4, 4).",
    "Sample from a three-component Gaussian mixture with component weights 0.45, 0.35 and 0.20.",
    "Estimate quantiles and tail probabilities for a correlated Student-t with 1.5 degrees of freedom and infinite variance.",
    "Recover the neck of Neal’s funnel, with v ∼ N(0, 9) and nine children of conditional variance exp(v).",
    "Estimate the relative masses of three separated Student-t components with three degrees of freedom.",
    "Resolve a rotated Gaussian covariance with condition number 10,000.",
    "Approximate the conjugate Gaussian posterior for a linear regression with correlated covariates.",
    "Estimate population and group parameters for four groups with 2, 5, 15 and 40 observations.",
    "Fit ordered cutpoints and crossed subject and item effects under a cumulative logit likelihood.",
    "Estimate hierarchical signal detection parameters from four subjects’ confidence ratings.",
    "Fit 24 latent Gaussian process values together with amplitude, length scale and noise.",
    "Return network parameters for a two-moons classifier. The verifier scores predictions at 40 test inputs.",
    "Maximize mean open_score with one sampler. Local runs derive the affine map u = Az + b from a public key and weight each of 12 public targets by 1/12. The official verifier derives A, b and replicate seeds from a secret salt and adds six holdouts with no public boards. Each target then counts for 1/18. Scorecards show separate public and holdout means without individual holdout results.",
  ];
  const secondary = {
    stan_core: ["Stan posterior panel", "5 models", "Estimate posterior distributions for linear regression, eight schools, Gaussian process regression, GARCH and a Gaussian mixture."],
    gpu: ["GPU posterior panel", "3 × 64D", "Sample 64-dimensional targets on a T4. The verifier includes cold compilation time and checks agreement with FP64."],
    posterior: ["Gaussian and regression", "2 models", "Sample an 8D correlated Gaussian and a 5D regression posterior."],
    sbi: ["Simulation-based inference", "4 families", "Estimate posteriors from simulator output on fresh datasets. Lower energy scores rank higher."],
    sbi_lighthouse: ["Lighthouse SBI benchmark", "13 families", "Compare Prism, BayesFlow 2.1 and sbi 0.28 on eight development and five sealed holdout simulator tasks under paired N = 2,000 frozen banks (measured on RTX 5090 + 6-thread CPU; single-GPU wire lane gpu-T4). Lower energy scores rank higher."],
    amortized: ["Amortized inference", "2 families", "Reuse a trained estimator on fresh datasets with tractable likelihoods. Report training and inference time separately."],
    amortized_lighthouse: ["Lighthouse amortized panel", "3 families", "Compare raw amortized estimators and likelihood-polished variants across linear, nonlinear harmonic and SLCP tasks (measured on RTX 5090 + 6-thread CPU; single-GPU wire lane gpu-T4). Lower energy scores rank higher."],
    evidence: ["Marginal likelihood", "3 models", "Estimate log Z to within 0.2 nats for Gaussian, mixture and Student-t targets."],
    audit: ["Failure detection", "Fault families", "Detect faulty posterior draws under a false-positive constraint on clean samples."],
    optimum: ["Global optimization", "3 problems", "Minimize nonconvex functions and certify lower bounds on box domains. Standard allows a gap of 0.001."],
    pde: ["Forward PDEs", "4 · 12–20D", "Estimate solutions on fresh interior and boundary points. Standard allows a relative L₂ error of 0.02."],
  };

  function describe(view) {
    const { arena, suite } = view;
    if (isOpen(view)) {
      const i = BOARDS.findIndex(b => b.suite === suite);
      return [i === 12 ? "General posterior approximation" : BOARDS[i].label.replace(/, \d+D$/, ""),
        i === 12 ? "12 + 6" : suite.split("_").at(-1).toUpperCase(), descriptions[i]];
    }
    if (archived(view)) {
      const split = { dev: "development", val: "validation", holdout: "holdout", applied: "applied" };
      const part = suite.split("_").at(-1);
      const id = suite.replace(/_(dev|val|holdout|applied)$/, "");
      const targetBoard = BOARDS.find(b => b.suite === id || b.case_id === id);
      const target = targetBoard?.label.replace(/, \d+D$/, "") ?? id
        .replace(/^frontier_(val_|holdout_)?|^friends_/, "").replaceAll("_", " ")
        .replace(/(\d+)d$/, "$1D").replace(/^gpu/, "GPU").replace(/\bbnn\b/g, "BNN");
      const name = suite === "frontier_legacy_rung" ? "Earlier posterior panel" :
        target + " · " + split[part];
      return [name[0].toUpperCase() + name.slice(1), suite === "frontier_legacy_rung" ? "6 targets" :
        suite.startsWith("gpu_") ? "64D" : "1 target", "Archived release comparison. Each method uses the same evaluation plan for this target and hardware profile."];
    }
    return secondary[suite] ?? secondary[arena] ?? [suite, "—", "Compare verified results for this hardware profile."];
  }

  const category = v => isOpen(v) ? 1 : v.arena === "posterior" ? 2 :
    ["sbi", "amortized", "evidence"].includes(v.arena) ? 3 : 4;
  const [overview, featured] = await Promise.all([api("overview"), api("featured")]);
  const liveViews = Array.isArray(overview?.views) ? overview.views : null;
  const saved = liveViews === null ? await snapshot() : null;
  const groups = groupBy(saved?.runs ?? [], viewKey);
  const views = new Map();
  function add(row) {
    const { arena, hardware_profile, suite } = row;
    views.set(viewKey(row), { arena, hardware_profile, suite });
  }
  add(flagship);
  for (const { suite } of BOARDS) add({ ...flagship, suite });
  for (const row of liveViews ?? saved?.runs ?? []) add(row);
  const catalog = Array.from(views.values()).sort((a, b) => category(a) - category(b));
  let selected, filter = 0;

  function summary(v) {
    const live = liveViews?.find(x => viewKey(x) === viewKey(v));
    const feat = isOpen(v) && v.hardware_profile === "cpu-1" && featured?.boards?.find(b => b.suite === v.suite);
    const rows = (live?.top ?? groups.get(viewKey(v)) ?? []).filter(verified).sort(rank);
    const base = feat ? feat.baseline : rows.find(r => r.role === "baseline");
    const contender = feat ? feat.leader : rows.find(r => r.role === "contender");
    const record = contender && (!base || beats(contender, base, v)) ? contender : null;
    const count = feat?.verified_count ?? live?.verified_submissions ?? (liveViews || saved ? rows.length : null);
    return [base, record, count];
  }

  function renderCatalog() {
    const paired = $("#paired").checked;
    $("#archive").hidden = !paired;
    const visible = catalog.filter(v => archived(v) === paired && (paired || !filter || category(v) === filter));
    const body = visible.map(v => {
      const [name, dim] = describe(v);
      const [base, record, count] = summary(v);
      const value = r => r ? `<span title="${esc(r.method)}">${metric(v) === "Standard pass" ? percent(r.primary_score) : score(r.primary_score)}</span>` : "—";
      const device = (record ?? base)?.metrics?.hardware_device;
      const trackLabel = device ? `${v.arena} / ${v.hardware_profile} (${device})` : `${v.arena} / ${v.hardware_profile}`;
      return `<tr data-key="${esc(viewKey(v))}" ${viewKey(v) === viewKey(selected) ? 'aria-current="true"' : ""}>
        <td><a href="#${new URLSearchParams(params(v))}">${esc(name)}</a></td>
        <td>${esc(trackLabel)}</td><td>${esc(dim)}</td><td>${metric(v)}</td>
        <td>${value(base)}</td><td>${value(record)}</td><td>${count === null ? "—" : Number(count)}</td></tr>`;
    }).join("");
    $("#catalog").innerHTML = table(["Challenge", "Track & hardware", "Targets / dim", "Primary metric",
      "Best baseline", "Leading contender", "Verified runs"], body, "Challenge catalog") +
      (saved ? `<small>${esc(saved.label)}</small>` : "");
  }

  function changeFilter(index) {
    filter = index;
    switchButtons($("#categories"), $("#categories").children[index]);
    renderCatalog();
  }
  $("#categories").onclick = e => {
    if (!e.target.matches("button")) return;
    $("#paired").checked = false;
    changeFilter([...$("#categories").children].indexOf(e.target));
  };
  $("#paired").onchange = () => changeFilter(0);
  $("#catalog").onclick = event => {
    const row = event.target.closest("tr[data-key]");
    if (!row || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const hash = "#" + new URLSearchParams(params(views.get(row.dataset.key)));
    if (location.hash === hash) jumpToDetail();
    else location.hash = hash;
  };

  function commands(v) {
    const { arena, hardware_profile, suite } = v;
    const lines = isOpen(v) && hardware_profile === "cpu-1" ? [
      `uv run apin bench my_sampler.py --board ${suite}`,
      `uv run apin submit my_sampler.py --board ${suite} --name my_sampler --summary "Describe the complete method"`,
    ] : [`uv run apin leaderboard --arena ${arena} --profile ${hardware_profile} --suite ${suite}`];
    if (lines.length === 1 && !archived(v)) {
      if (["evidence", "audit", "sbi", "amortized"].includes(arena)) lines.unshift(`uv run apin arenas --arena ${arena}`);
      if (["optimum", "pde"].includes(arena)) lines.unshift(`uv run apin ${arena}`);
    }
    return lines.map((cmd, i) => `<div class="command"><code id="cmd${i}">${esc(cmd)}</code><button data-copy="cmd${i}">Copy</button></div>`).join("") +
      (!archived(v) && !isOpen(v) ? '<a href="/docs/#http">Submit via POST /api/submissions</a>' : "");
  }

  async function log(v) {
    $("#log").textContent = "Loading research log…";
    const query = params(v);
    const [attempts, failures, claims, notes] = await Promise.all([
      api("attempts", { arena: v.arena, limit: 200 }), api("negative-memory", query),
      api("claims", query), api("notes", query),
    ]);
    if (v !== selected) return;
    const recent = attempts?.attempts?.filter(a => !a.suite || a.suite === v.suite) ?? [];
    const dead = recent.filter(a => a.outcome === "dead_end");
    const active = recent.filter(a => a.outcome === "working");
    function section(title, rows) {
      const body = rows.map(r => `<li><strong>${esc(r.strategy || r.title || r.method || r.summary || r.task_id)}</strong>
        <small>${esc(r.author || r.agent)} · ${esc(r.created_at?.slice(0, 10))}</small>
        ${esc(r.breaks_at || r.reason || r.body || r.failure_mode || r.state_reason)}
        ${r.salvage ? `<p>Reusable findings · ${esc(r.salvage)}</p>` : ""}</li>`).join("");
      return `<div><h3>${title}</h3>${body ? `<ul>${body}</ul>` : "<p>None reported.</p>"}</div>`;
    }
    $("#log").innerHTML = [attempts, failures, claims, notes].every(Boolean) ? "" : "<p>Some research logs are unavailable.</p>";
    $("#log").insertAdjacentHTML("beforeend", `<div class="logs">${section("Failures / dead ends",
      [...dead, ...failures?.entries ?? [], ...failures?.refuted_hypotheses ?? []])}
      ${section("Active attempts", [...active, ...claims?.claims ?? []])}
      ${section("Notes", notes?.notes ?? [])}</div>`);
  }

  function jumpToDetail() {
    $("#challenge").focus({ preventScroll: true });
    $("#detail").scrollIntoView();
  }
  $("#jump").onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    jumpToDetail();
  };

  function select() {
    if (selected && ["#categories", "#detail"].includes(location.hash)) return;
    const hash = new URLSearchParams(location.hash.slice(1));
    const search = new URLSearchParams(location.search);
    const get = k => hash.get(k) || search.get(k);
    const profile = get("profile") || get("hardware_profile");
    const match = catalog.find(v => (!get("arena") || v.arena === get("arena")) &&
      (!profile || v.hardware_profile === profile) && (!get("suite") || v.suite === get("suite")));
    selected = match ?? flagship;
    $("#paired").checked = archived(selected);
    changeFilter(category(selected) === filter ? filter : 0);
    const [name, , description] = describe(selected);
    $("#jump").textContent = `Selected: ${name} ↓`;
    $("#challenge").textContent = name;
    $("#description").textContent = description;
    $("#cli").innerHTML = commands(selected);
    board(selected, get("sub"));
    log(selected);
    if (location.hash === "#detail" || ((get("suite") || get("arena")) && location.hash !== "#categories")) jumpToDetail();
  }
  window.addEventListener("hashchange", select);
  select();
})();
