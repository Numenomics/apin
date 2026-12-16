"use strict";
const $ = (id) => document.getElementById(id);
const names = {
  exact_bimodal_2d: "Bimodal",
  exact_multimodal_4d: "Multimodal",
  exact_student_t_4d: "Student t",
  exact_funnel_10d: "Funnel",
  ill_cond_gaussian_100d: "Ill-conditioned Gaussian",
  student_t_mix_10d: "Student t mixture",
  val_rotated_multidriver_funnel_16d: "Rotated multidriver funnel",
  val_twisted_banana_12d: "Twisted banana",
  val_logistic_tail_bimodal_8d: "Logistic-tail bimodal",
  holdout_crossed_hierarchy_20d: "Crossed hierarchy",
  holdout_skew_anisotropic_64d: "Skew anisotropic",
  holdout_laplace_multimodal_10d: "Laplace multimodal",
  pdb_eight_schools_centered: "Eight schools (centered)",
  pdb_eight_schools_noncentered: "Eight schools (noncentered)",
  pdb_gp_regr: "GP regression",
  pdb_garch11: "GARCH(1,1) volatility",
  pdb_low_dim_gauss_mix: "Ordered Gaussian mixture",
  pdb_blr: "Bayesian linear regression",
  pdb_lotka_volterra: "Lotka–Volterra",
  pdb_arma11: "ARMA(1,1)",
  friends_few_group_j4: "Few groups, J = 4",
  friends_gp_lengthscale_funnel: "GP length-scale funnel",
  friends_hmetad_sdt: "Hierarchical meta-d′",
  friends_ordinal_j5_k4: "Ordinal, J = 5, K = 4",
  friends_bnn_xor_moons: "XOR moons",
  friends_breast_cancer_bnn: "Breast cancer",
  friends_digits_bnn: "Digits",
  gpu_highd_bimodal_64d: "Bimodal",
  gpu_blr_50k_64d: "BLR, N = 50k",
  gpu_hier_500g_20k: "Hierarchy, N = 20k",
  two_moons: "Two moons",
  slcp: "SLCP",
  slcp_distractors: "SLCP + distractors",
  gaussian_linear_10d: "Gaussian linear",
  bernoulli_glm_raw: "Bernoulli GLM",
  inverse_kinematics_4d: "Inverse kinematics",
  ddm_varn: "Drift diffusion",
  lotka_volterra_ts: "Lotka–Volterra",
  holdout_gaussian_mixture_2d: "Gaussian mixture",
  holdout_stochastic_sir: "Stochastic SIR",
  holdout_ricker_chaotic_ts: "Chaotic Ricker",
  holdout_simformer_tree_7d: "Simformer tree",
  holdout_hierarchical_funnel_16d: "Hierarchical funnel",
  amortized_linear_4d: "Conjugate linear",
  amortized_harmonic_3d: "Nonlinear harmonic",
  amortized_slcp_5d: "Amortized SLCP",
  pfn_nig_v1: "Conjugate NIG",
  pfn_bma_v1: "Discrete BMA",
  pfn_robust_v1: "Heavy-tail Student t",
  pfn_mmm_grid_v1: "Adstock-Hill grid MMM",
  pfn_gp_v1: "Exact GP",
  pfn_glmm_v1: "Bernoulli GLMM",
  pfn_its_v1: "Interrupted series",
  pfn_pool_v1: "Hierarchical pooling",
  pfn_synth_v1: "Simplex AR control",
  pfn_mmm_v1: "2-channel Bayesian MMM",
  blind_gp_matern: "Matérn-3/2 GP",
  blind_duplicate_latent: "Duplicate latent sites",
  blind_hetero_heavy: "Heteroscedastic t₄",
  blind_ar_shift: "AR(1) + covariate shift",
  frontier_porous_darcy_32d: "Porous Darcy PDE",
  frontier_hierarchical_ddm_24d: "Hierarchical DDM",
  frontier_ill_posed_inverse_64d: "Ill-posed inverse",
  frontier_damped_spectral_24d: "Damped spectroscopy",
};
const { engineName, iidSizesFor, iidLabel, certified, outcome, outcomeLabels, candidatesFor, winners, distribution, lower, measure, benchmarkRows, sbiStatus } =
  EvalResults;
const rowLadder = (rs) => {
  const sample = rs?.flatMap((r) => Object.values(r.methods ?? {})).find((m) => m?.n_draws);
  return iidSizesFor(sample?.n_draws ?? current?.data?.provenance?.iid_sizes?.Precision ?? 1000);
};
const suites = ["Diagnostic Spine", "Applied & Predictive", "Accelerator Scaling", "Prism", "Epistemic PFN"];
const destinations = {
  overview: "Overview",
  cascade: "Cascade",
  versions: "Cascade versions",
  prism: "Prism",
  pfn: "Epistemic PFN",
};
const pillar = (suite) => suite === 4 ? "pfn" : suite === 3 ? "prism" : "cascade";
const splits = {
  dev: "Dev",
  val: "Val",
  holdout: "Sealed",
  posteriordb: "posteriordb",
  posteriordb_holdout: "posteriordb · Sealed",
  classical: "Classical",
  bnn: "BNN",
  gpu: "GPU",
  amortized: "Oracle",
  blind: "Blind",
  frontier: "Frontier",
};
const metrics = {
  bias_ess: "Bias-ESS",
  debiased_bias_ess: "Debiased Bias-ESS",
  mean_std_risk: "Mean standardized risk",
  bias_ess_per_s: "Bias-ESS/s",
  bias_ess_per_1k_evals: "Bias-ESS/1k evals",
  wall_s: "Wall time (s)",
  iid: "iid@n pass",
};
const pred = { elpd: "ELPD", mean_nll: "Mean NLL", brier: "Brier", ece: "ECE", accuracy: "Accuracy" };
const gpu = {
  bias_ess: "Bias-ESS",
  debiased_bias_ess: "Debiased Bias-ESS",
  mean_std_risk: "Mean standardized risk",
  bias_ess_per_s: "Bias-ESS/s",
  wall_s: "Wall s",
  mean_err: "Mean error",
  spread_err: "Spread error",
  tail_err: "Tail error",
  asinh_mmd: "asinh MMD",
  min_ess_bulk: "Min bulk ESS",
  min_ess_tail: "Min tail ESS",
  max_split_rhat: "Max split R̂",
};
const sbiMetrics = {
  energy_score: "Energy score",
  es_skill: "Energy skill",
  heldout_log_q: "Held-out log q",
  ref_c2st: "Reference C2ST",
  coverage_90: "90% coverage",
  train_s: "Training (s)",
  infer_ms: "Inference (ms/obs)",
  total_wall_k1000_s: "1,000 observations (s)",
};
const pfnMetrics = {
  energy_score: "Energy score",
  joint_nll: "Joint NLL / resp",
  marginal_crps: "Marginal CRPS",
  marginal_nll: "Marginal NLL",
  coverage_90: "90% coverage",
  infer_ms: "Infer (ms/task)",
};
const sbiPreferred = [
  "prism",
  "bf_flow_matching",
  "bf_coupling_spline",
  "bf_coupling_affine",
  "bf_diffusion",
  "sbi_npe_nsf",
  "sbi_fmpe",
  "sbi_npse",
  "aegis_repaired_static_mask",
  "cascade_repeated",
];
const amortPreferred = [
  "prism",
  "prism_raw",
  "amortized_npe_oracle_polished",
  "bf_coupling_spline_oracle_polished",
  "bf_coupling_affine_oracle_polished",
  "sbi_npe_nsf_oracle_polished",
  "aegis_repaired_static_mask_oracle_polished",
  ...sbiPreferred.slice(1),
];
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const label = (r) => (Object.hasOwn(names, r.target) ? names[r.target] : r.target);
const charts = EvalCharts({ esc, label, fmt });
const group = (r) => (Object.hasOwn(splits, r.split) ? splits[r.split] : r.split);
const laneName = (lane) => EvalResults.laneName(lane, current.data);
const lanesFor = (suite) => EvalResults.lanesFor(rows, suite);
const direction = (k) => k === "coverage_90" ? " (target 0.90)" : lower.includes(k) ? " ↓" : " ↑";
const metricLabel = (k, name) => name + direction(k);
const engines = (rows) => [...new Set(rows.flatMap((r) => Object.keys(r.methods)))];
const predictive = () => Object.hasOwn(pred, s.metric);
const byEval = "bias_ess_per_1k_evals";
const state = () => ({
  page: "overview",
  suite: 0,
  lane: null,
  metric: "bias_ess",
  target: null,
  engine: null,
  sort: null,
  summary: true,
  sbiView: "sbi",
  pfnView: "declared",
  verScope: "all",
  verMetric: "bias_ess",
  verTarget: null,
  verId: null,
  offset: 0,
});
let s = state(),
  rows = [],
  manifest,
  publishedRev,
  current,
  version = 0;
const compactSbi = matchMedia("(width < 1100px)");
const pageSize = () => (compactSbi.matches ? 4 : 7);
const narrowGPU = matchMedia("(max-width:1220px)");
const preference = matchMedia("(prefers-color-scheme: dark)");
function theme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").innerHTML =
    '<span class="' +
    (!dark ? "on" : "") +
    '">Light</span> / <span class="' +
    (dark ? "on" : "") +
    '">Dark</span>';
  $("theme").setAttribute("aria-pressed", String(dark));
}
theme(preference.matches);
preference.onchange = () => theme(preference.matches);
$("theme").onclick = () => {
  preference.onchange = null;
  theme(document.documentElement.dataset.theme !== "dark");
};

function fmt(v, k) {
  if (v === Infinity || v === -Infinity) return v < 0 ? "−∞" : "∞";
  if (!Number.isFinite(v)) return "–";
  if (k === "evals" || k === "divs") return v.toLocaleString("en-US");
  if (k === "iid") return v ? String(v) : "Fail";
  if (v === 0) return "0";
  const digits =
    ["energy_score", "es_skill", "ref_c2st", "coverage_90", "sbc_ks_stat", "marginal_crps", "decision_crps", "wall_s", byEval].includes(k)
      ? 3
      : ["heldout_log_q", "total_wall_k1000_s", "train_s", "infer_ms", "elpd", "bias_ess", "bias_ess_per_s", "min_ess_bulk", "min_ess_tail"].includes(k)
        ? Math.abs(v) >= 100 && ["infer_ms", "train_s"].includes(k)
          ? 1
          : 2
        : 4;
  return Math.abs(v) < 10 ** -digits ? v.toPrecision(2) : v.toFixed(digits);
}
function number(m, k, format = fmt) {
  if (m?.pfn && ((k === "joint_nll" && m.joint_nll_infinite) || (k === "excess_nll" && m.excess_nll_infinite)))
    return "∞";
  if (outcome(m, k) !== "ok") return '<span class="flag">—</span>';
  return format(measure(m, k), k);
}
function status(m) {
  if (predictive() || outcome(m) !== "ok") return "";
  const { warnings, unwarned } = EvalResults.diagnosticHealth([m]);
  return (warnings ? `<sup title="Diagnostic warning in ${warnings} runs">△</sup>` : "") +
    (unwarned ? `<sup title="Unwarned accuracy discrepancy in ${unwarned} runs">◇</sup>` : "");
}
function kernel(m) {
  return (
    m?.routing_kernel
      ?.replaceAll("WalnutsNuts", "WALNUTS")
      .replaceAll("RowMhmc", "ROW-MHMC")
      .replaceAll("×", " ×")
      .replaceAll("+", " + ") || ""
  );
}
const button = (key, id, text, active) =>
  `<button data-${key}="${esc(id)}" aria-pressed="${active}">${text}</button>`;
function navigation() {
  const available = new Set(rows.map((r) => pillar(r.suite)));
  if (current?.data?.cascade_versions?.versions?.length) available.add("versions");
  const tabs = Object.entries(destinations)
    .filter(([id]) => id === "overview" || available.has(id))
    .map(([id, title]) => button("destination", id, title, s.page === id))
    .join("");
  return `<nav class="sections" aria-label="Evaluation report">${tabs}
    <span class="date">${esc(current.data.date)}</span></nav>`;
}

function budgetLine(b, lane = s.lane) {
  const count = (n) => n.toLocaleString("en-US");
  const rule = EvalResults.peerRule(b, rows.filter((r) => r.lane === lane && r.suite < 2));
  if (rule === "Default schedules") {
    const details = b.package_defaults
      ? [
          "native peer defaults",
          b.n_draws && "Cascade " + count(b.n_draws) + " draws",
          "uncapped metered evals · no wall timeout",
        ].filter(Boolean)
      : [
          b.warmup && count(b.warmup) + " peer warmup/chain",
          b.n_draws && count(b.n_draws) + " kept draws",
          "uncapped metered evals · no wall timeout",
        ].filter(Boolean);
    return `<strong class="badge">${rule}</strong> ${esc(details.join(" · "))}`;
  }
  const own = [b.max_evaluations > 0 && count(b.max_evaluations) + " evals", b.max_seconds > 0 && b.max_seconds + " s"].filter(Boolean);
  const peer = [
    b.peer_max_evals === 0 ? "uncapped evals" : b.peer_max_evals > 0 &&
      "configured cap of " + count(b.peer_max_evals) + " evals",
    b.peer_timeout_seconds > 0 && b.peer_timeout_seconds + " s timeout",
  ].filter(Boolean);
  return `<strong class="badge">${rule}</strong> ${esc([
    own.length && "Cascade " + own.join(" / "),
    peer.length && "Peers " + peer.join(" / "),
  ].filter(Boolean).join(" · "))}`;
}
function budgetStrip(budget) {
  const rules = new Map();
  for (const [lane, b] of Object.entries(budget ?? {})) {
    if (!lane.startsWith("cpu-")) continue;
    const line = budgetLine(b, lane);
    if (!rules.has(line)) rules.set(line, []);
    rules.get(line).push(lane);
  }
  return [...rules].map(([line, lanes]) =>
    `<div>${rules.size > 1 ? esc(lanes.join(", ")) + " " : ""}${line}</div>`).join("");
}
function provenance(data) {
  const { host = {}, engine = {}, gpu = {}, budget } = data.provenance ?? {};
  const sha = engine.git_sha ?? engine.numenomics_git_sha ?? data.numenomics_git_sha;
  const version = engine.version ?? engine.numenomics_version;
  const seeds = data.paper_evals?.n_seeds;
  const releaseName = data.label?.split(" — ")[0] || data.rev || "Run report";
  const name = [
    version && !releaseName.includes(version) && "Numenomics " + version,
    sha && "Engine " + String(sha).slice(0, 10),
  ].filter(Boolean);
  const device = host.gpu_model || gpu.nvidia_smi?.split(",")[0];
  const hardware = typeof data.hardware === "string" ? data.hardware : data.hardware_badge;
  const scoring = data.provenance?.scoring?.split(":")[0];
  const cores = host.cpu_cores ?? host.physical_cores ?? host.cpu_count;
  const machine = [
    host.cpu_model, cores && cores + " cores", host.logical_cpus && host.logical_cpus + " logical CPUs",
    host.cpu_affinity && "allocated " + host.cpu_affinity,
    device && !hardware?.includes(device) && device,
  ].filter(Boolean).join(" · ");
  const protocol = budgetStrip(budget);
  return `<section class="provenance" aria-label="Run provenance">
    <div><h2>${esc(releaseName)}</h2>
      <span title="${esc(sha)}">${esc([name.join(" "), scoring, seeds && seeds + " seeds per target"].filter(Boolean).join(" · "))}</span>
    </div>
    ${hardware || machine ? `<div><b>Measured hardware</b><span>${esc([machine, hardware?.replace(/^apin bake-off · /, "")].filter(Boolean).join(" · "))}</span></div>` : ""}
    ${protocol ? `<div class="budget">${protocol}</div>` : ""}
  </section>`;
}
function frontierRange(rs) {
  const dims = rs.filter((r) => r.split === "frontier" && r.dim).map((r) => r.dim);
  if (!dims.length) return "";
  const lo = Math.min(...dims), hi = Math.max(...dims);
  return (lo === hi ? lo + "D" : lo + "D–" + hi + "D") + " frontier";
}
function gateSummary(stats, n) {
  const h = stats.health;
  if (h.runs) return `${h.clean} clean · ${h.warnings} warnings · ${h.unwarned} unwarned discrepancies · ${h.runs - h.clean - h.warnings} unmeasured`;
  return stats.measured
    ? `${stats.converged}/${stats.measured} pass R̂ ≤ 1.01 · 0 div${stats.measured < n ? " (" + (n - stats.measured) + " unmeasured)" : ""}`
    : "Convergence unmeasured";
}
function overviewRow(group, index) {
  const { suite, lane, split, track, targets, stats } = group;
  const { met, marks, metric, score, total, ok, flagged } = stats;
  const title = [
    split?.startsWith("posteriordb") ? splits[split] : "Diagnostic Spine", split === "bnn" ? "Applied BNN" : "Applied classical", "Accelerator Scaling",
    track === "sbi" ? "Simulator-only" : "Amortized & oracle", track === "blind" ? "Blind discovery" : "Declared structural",
  ][suite];
  const k = targets[0].k;
  const context = suite === 4 ? [track === "blind" ? "PFN Auto" : "PFN v2", k && "K = " + k].filter(Boolean).join(" · ")
    : suite === 3 ? [lanesFor(3).length > 1 && lane, frontierRange(targets)].filter(Boolean).join(" · ") : laneName(lane);
  const stdIid = rowLadder(targets).Standard;
  const criterion = suite === 4 ? "Below TabPFN v2" : suite === 3 ? "Best energy" : suite === 2 ? "≥ BlackJAX" : "≥ iid@" + stdIid;
  const strip = marks.map((mark, i) => {
    const hint = { met: criterion, other: "Other result", missing: "Unavailable" }[mark];
    return `<i class="${mark}" title="${esc(label(targets[i]))} · ${hint}"></i>`;
  }).join("");
  const n = targets.length;
  const gate = suite < 2 && stats.measured ? gateSummary(stats, n) : "";
  const intervals = targets.filter((r) => r.paired?.low != null);
  const supported = intervals.filter((r) => r.paired.outcome === "win").length;
  const paired = intervals.length ? `${supported}/${intervals.length} paired 95% intervals lie below zero.` : "";
  const medianName = (suite === 3 ? sbiMetrics : suite === 4 ? pfnMetrics : metrics)[metric];
  const available = marks.filter((m) => m !== "missing").length;
  const result = available ? met + "/" + available : "–";
  const done = total ? ok + "/" + total : "–";
  return `<button class="report-row" data-group="${index}">
    <span class="subject">${title}<small>${esc(context)}</small></span>
    <span class="marks" aria-hidden="true">${strip}</span>
    <span class="outcome"><b>${result}</b> ${criterion}</span>
    <span class="value"><span class="sr-only">Median ${medianName} </span>${fmt(score, metric)}</span>
    <span class="finished"><span class="sr-only">Completed </span>${done}</span>
    <span class="issues${flagged ? " alert" : ""}"><span class="sr-only">Flagged </span>${flagged}</span>
    ${gate || paired ? `<span class="gate">${gate || paired}</span>` : ""}
  </button>`;
}
function overview() {
  const groups = EvalResults.reportGroups(rows).map((g, index) => ({ ...g, index, stats: EvalResults.reportStats(g) }));
  const description = {
    cascade: "Posterior inference",
    prism: "Simulation-based inference",
    pfn: "Joint posterior prediction",
  };
  const measure = { cascade: "Bias-ESS ↑", prism: "Energy skill ↑", pfn: "Energy score ↓" };
  const bands = Object.entries(description).map(([id, subtitle]) => {
    const part = groups.filter((g) => pillar(g.suite) === id);
    if (!part.length) return "";
    const caption = {
      cascade: "Diagnostics describe accuracy and convergence separately from measured scores.",
      prism: "Best energy counts the lowest score among completed contenders, excluding the prior control.",
      pfn: "The criterion counts families with lower mean energy than native TabPFN v2. A negative difference favors PFN.",
    }[id];
    return `<section class="band">
      <div class="intro">
        <h2><button data-open="${id}">${destinations[id]}<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M6 3l6 6-6 6"/></svg></button></h2>
        <p>${subtitle}</p>

      </div>
      <div class="report-grid">
        <div class="report-head">
          <span>Evaluation</span><span class="mark-head">Targets</span><span>Criterion met</span>
          <span>Median ${measure[id]}</span><span>${id === "cascade" ? "Runs ok" : "Completed"}</span><span>Diagnostics</span>
        </div>
        ${part.map((g) => overviewRow(g, g.index)).join("")}
        <p class="caption">${caption}</p>
      </div>
    </section>`;
  }).join("");
  return provenance(current.data) + `<div class="report-key">
    <span><i class="met"></i>Met criterion</span><span><i class="other"></i>Other result</span>

    ${groups.some((g) => g.stats.marks.includes("missing")) ? '<span><i class="missing"></i>Unavailable</span>' : ""}
  </div>` + bands + `<p class="caption report-note">Each mark represents one target. Medians use measured scores. The diagnostics column counts targets with warnings or unwarned accuracy discrepancies. GPU comparisons use BlackJAX NUTS on the same target.</p>`;
}

function metricChoices() {
  if (s.suite === 4) return pfnMetrics;
  if (s.suite === 3) return sbiMetrics;
  if (s.suite === 2) return gpu;
  return predictive() ? pred : metrics;
}
function hasCost(rs) {
  return rs.some((r) => Object.values(r.methods).some((m) => m.total_wall_k1000_s != null));
}
function toolbar(rs) {
  const suiteRows = rows.filter((r) => r.suite === s.suite && r.lane === s.lane);
  const choices = metricChoices();
  const options = Object.entries(choices)
    .filter(([k]) => !["mean_std_risk", "debiased_bias_ess"].includes(k) ||
      rs.some((r) => Object.values(r.methods).some((m) => measure(m, k) != null)))
    .filter(([k]) => k !== "total_wall_k1000_s" || hasCost(rs))
    .map(([k, v]) => `<option value="${k}" ${k === s.metric ? "selected" : ""}>${metricLabel(k, v)}</option>`)
    .join("");
  const lanes = lanesFor(s.suite);
  const hardware = lanes.length > 1
    ? `<div class="lanes" role="group" aria-label="Hardware lane">${lanes.map((l) => button("lane", l, esc(laneName(l)), s.lane === l)).join("")}</div>`
    : `<span class="lane">${esc(laneName(s.lane))}</span>`;
  const tabs = [];
  if (s.page === "cascade") {
    suites.slice(0, 3).forEach((title, i) => {
      if (lanesFor(i).length) tabs.push(button("suite", i, title, s.suite === i));
    });
  } else {
    const tracks = s.suite === 3
      ? { sbi: "Simulator-only", amortized: "Amortized & Oracle-Polished" }
      : { declared: "Declared Structural", blind: "Blind Discovery" };
    for (const [track, title] of Object.entries(tracks)) {
      const n = suiteRows.filter((r) => r.track === track).length;
      if (n) tabs.push(button(s.suite === 3 ? "sbi" : "pfn", track, title + "<small>" + n + "</small>", rs[0].track === track));
    }
  }
  const bnn = suiteRows.filter((r) => r.split === "bnn").length;
  const views = s.suite === 1 && bnn
    ? `<div class="lanes" role="group" aria-label="Applied benchmark">
      ${button("view", "posterior", "All posteriors (" + suiteRows.length + ")", !predictive())}
      ${button("view", "predictive", "Held-out BNN predictions (" + bnn + ")", predictive())}</div>` : "";
  let note = "";
  if (s.suite < 2) {
    const budget = current.data.provenance?.budget?.[s.lane] ?? current.data.budget;
    const stats = EvalResults.reportStats({ suite: s.suite, targets: rs });
    note = `${budget ? budgetLine(budget) : ""} <span>${gateSummary(stats, rs.length)}</span>`;
  } else if (s.suite === 3) {
    const cuts = [...new Set(rs.map(group))].map((name) =>
      `<span class="split-tag">${esc(name)} ${rs.filter((r) => group(r) === name).length}</span>`).join("");
    note = `${cuts}<strong>${frontierRange(rs)}</strong> ${s.sbiView === "amortized" ? "A + marks oracle polishing. Prism raw uses the simulation bank alone." : "All contenders use the same frozen simulation bank."}`;
  } else if (s.suite === 4) {
    note = `${rs[0].k ? "<strong>Paired K = " + rs[0].k + "</strong>" : ""}
      ${s.pfnView === "blind" ? "Each method receives the same raw tables without structural tags." : "Joint prediction with declared family structure and native TabPFN v2."}`;
  }
  return `<div class="toolbar">
    <div class="suites" role="group" aria-label="Evaluation suite">${tabs.join("")}</div>
    <div class="controls">${hardware}<label><span>Measure &nbsp;</span><select id="metric" aria-label="Matrix measure">${options}</select></label></div>
    </div>${views || note ? `<div class="views">${views}<div class="protocol caption">${note}</div></div>` : ""}`;
}

// Increase precision only when rounding would conceal a lead.
function scoreFormat(row, key, best, values) {
  const leaders = [...best].map((id) => measure(row.methods[id], key));
  const collision = (format) => leaders.some((w) => values.some((v) => v !== w && format(v, key) === format(w, key)));
  if (!collision(fmt)) return fmt;
  for (let digits = 4; digits <= 6; digits++) {
    const format = (v) => (Math.abs(v) < 10 ** -digits ? v.toPrecision(digits) : v.toFixed(digits));
    if (!collision(format)) return format;
  }
  return (v) => String(v);
}
function bestCell(row, best, format) {
  const k = s.metric;
  if (!best.size) {
    const noRef = k === "ref_c2st" && row.unavailable.includes(k);
    return `<td class="winner">${noRef ? "No ref" : "Unavailable"}</td>`;
  }
  const buttons = [...best].map((id) => {
    const name = esc(engineName(id)), value = format(measure(row.methods[id], k), k);
    return `<button data-target="${esc(row.target)}" data-engine="${esc(id)}"
      title="Show ${name} for ${esc(label(row))}"><span>${name}</span> ${value}</button>`;
  });
  return `<td class="winner best">${buttons.join("")}</td>`;
}
function matrixRow(r, first, count, ids) {
  const k = s.metric,
    selected = r.target === s.target,
    best = winners(r, k);
  const sbiMode = r.suite === 3;
  const eligible = sbiMode || predictive() ? new Map(candidatesFor(r, k)) : null;
  const values = eligible
    ? [...eligible.values()].map((m) => measure(m, k))
    : ids.map((e) => measure(r.methods[e], k)).filter(Number.isFinite);
  const min = Math.min(0, ...values),
    max = Math.max(0, ...values);
  const format = sbiMode ? scoreFormat(r, k, best, values) : fmt;
  const target = esc(r.target);
  const cells = ids
    .map((id) => {
      const m = r.methods[id],
        v = measure(m, k),
        focus = selected && id === s.engine;
      if (!m && r.split?.startsWith("posteriordb") && ["numpyro", "blackjax_nuts", "blackjax_smc"].includes(id)) {
        return '<td title="No JAX density for this Stan model">N/A</td>';
      }
      const hint = m?.pfn
        ? [
            label(r),
            engineName(id),
            m.status === "ok"
              ? "Completed (K = " + (m.k ?? r.k ?? 10) + ")"
              : m.skip_reason === "grade_a_only"
                ? "Analytical Grade-A oracle only"
                : m.status === "skipped" ? "Continuous regression only" : outcomeLabels[outcome(m, k)],
            m.provenance === "trained_under_meter"
              ? "Metered meta-train"
              : m.provenance === "inference_with_supplied_artifact"
                ? "Supplied checkpoint"
                : "",
            m.contrast_mode ? m.contrast_mode.replaceAll("_", " ") : "",
          ]
            .filter(Boolean)
            .join(" · ")
        : sbiMode
          ? [
              label(r),
              engineName(id),
              sbiStatus(m, k),
              m?.train_s != null ? "Train " + fmt(m.train_s, "train_s") + "s" : "",
            r.obs_kind && r.obs_kind !== "dense" ? r.obs_kind.replace("_", " ") : "",
          ]
            .filter(Boolean)
            .join(" · ")
        : [
            label(r),
            engineName(id),
            outcomeLabels[outcome(m, k)],
            !predictive() && iidLabel(m),
            !predictive() && m?.median_n_rel != null ? "Median n_rel " + m.median_n_rel : "",
            !predictive() && m?.worst_group,
            kernel(m),
          ]
            .filter(Boolean)
            .join(" · ");
      const route = kernel(m)
        .replaceAll("MultiChartBridge", "MCB")
        .replaceAll("ROW-MHMC", "ROW")
        .replaceAll("WALNUTS", "WN")
        .replaceAll(" ×2", "");
      const track =
        outcome(m, k) === "ok" && Number.isFinite(v) && k !== "iid" && (!eligible || eligible.has(id))
          ? `<span class="track" style="--value:${(100 * (v - min)) / (max - min || 1)}%"></span>`
          : "";
      const display =
        k === "iid" && outcome(m) === "ok" ? iidLabel(m).replace(" · ", '<span class="second"> · </span>') : number(m, k, format);
      const size = k !== "iid" && v != null && display.length >= 7 ? " long" : "";
      const routed = route && k !== "iid";
      return `<td class="${best.has(id) ? "best" : outcome(m, k) === "ok" ? "" : "flagged"} ${focus ? "focused" : ""}">
      <button class="cell${size}${routed ? " routed" : ""}" data-target="${target}" data-engine="${esc(id)}"
        title="${esc(hint)}" aria-pressed="${focus}">${display}${status(m)}${track}${routed ? '<span class="kernel">' + esc(route) + "</span>" : ""}</button></td>`;
    })
    .join("");
  return `<tr class="${selected ? "chosen" : ""}">
    ${first ? `<th class="group" scope="rowgroup" rowspan="${count}"><span>${esc(group(r))}</span></th>` : ""}
    <th class="target" scope="row"><button title="${target}" data-target="${target}" aria-pressed="${selected}">${esc(label(r))}</button></th>
    <td class="dim">${esc(r.dim ?? "–")}</td>${sbiMode ? bestCell(r, best, format) : ""}${cells}</tr>`;
}
function quarantine(cols) {
  const e = current.data.provenance?.excluded?.find((item) => item.suite === s.lane + "/holdout")?.evidence;
  if (s.suite !== 0 || !Number.isFinite(e?.max_drift) || !Number.isFinite(e?.drift_limit)) return "";
  const alternative = rows.find((r) => r.suite === 0 && r.lane !== s.lane && r.split === "holdout");
  return `<tbody><tr class="quarantine"><th scope="row" class="group"><span>Sealed</span></th><td colspan="${cols + 2}"><div>
    <span><b>Holdout quarantined.</b> Clock drift reached ${(100 * e.max_drift).toFixed(2)}%, above the ${100 * e.drift_limit}% limit. We excluded all ${esc(e.n_cells)} runs.</span>
    ${alternative ? `<button data-sealed="${esc(alternative.lane)}">View ${esc(alternative.lane)} holdout</button>` : ""}</div></td></tr></tbody>`;
}
function matrix(rs, ids) {
  const k = s.metric,
    n = rs.length;
  const head = ids
    .map((id) => {
      const [main, ...rest] = engineName(id).split(" ");
      return (
        `<th scope="col" data-engine="${esc(id)}">` +
        (id === "pathfinder" ? "Path<wbr>finder" : esc(main)) +
        (rest.length ? "<small>" + esc(rest.join(" ")) + "</small>" : "") +
        "</th>"
      );
    })
    .join("");
  const body = [...new Set(rs.map((r) => r.split))]
    .map((split) => {
      const part = rs.filter((r) => r.split === split);
      return "<tbody>" + part.map((r, i) => matrixRow(r, i === 0, part.length, ids)).join("") + "</tbody>";
    })
    .join("");
  const stats = ids.map((id) =>
    distribution(
      rs.map((r) => r.methods[id]),
      k,
    ),
  );
  const ladder = rowLadder(rs);
  const criterion =
    k === "wall_s"
      ? "Fastest with every seed at ≥iid@" + ladder.Intermediate
      : k === "coverage_90"
        ? "Closest to nominal 0.900 among completed engines"
        : (lower.includes(k) ? "Lowest" : "Highest") + (predictive() ? " among completed predictions" : " among measured engines");
  const sbiMode = s.suite === 3,
    pfnMode = s.suite === 4;
  const span = sbiMode ? 4 : 3;
  const completed = sbiMode || pfnMode || predictive();
  const counts = (a) => `<td>${completed ? a.measured : a.pass250}/${n}</td>`;
  const legend = !completed && stats.some((a) => a.health.runs)
    ? "△ Diagnostic warning · ◇ Unwarned discrepancy" : "";
  return `<div class="scroll"><table class="matrix ${sbiMode ? "sbi" : k === "iid" ? "rungView" : ""}" aria-label="${suites[s.suite]} by target and engine">
    <colgroup><col><col><col>${sbiMode ? '<col class="best-col">' : ""}<col span="${ids.length}"></colgroup>
    <thead><tr><th>Split</th><th>Target <span class="matrix-unit">${metricLabel(k, metricChoices()[k])}</span></th><th><i>${pfnMode ? "m" : "d"}</i></th>${sbiMode ? '<th scope="col">Best</th>' : ""}${head}</tr></thead>${body}${quarantine(ids.length)}
    <tfoot><tr><th scope="row" colspan="${span}">${k === "iid" ? "Median n (weaker seed)" : "Median"}</th>
      ${stats.map((a) => "<td>" + fmt(a.median, k) + "</td>").join("")}</tr>
    <tr class="counts"><th scope="row" colspan="${span}">${completed ? "Measured" : "≥iid@" + ladder.Standard}</th>
      ${stats.map(counts).join("")}</tr></tfoot>
    </table></div>
    <div class="key"><b>${criterion}</b><span class="alert">${legend}</span>
      <span>Medians use measured values.</span><span>Select a cell for details.</span></div>
    ${k === byEval ? '<p class="caption">Only engines that report evaluation counts appear in the matrix.</p>' : ""}
    ${k === "heldout_log_q" ? '<p class="caption">Sample-only engines have no closed-form density (–).</p>' : ""}
    ${pfnMode && (k === "joint_nll" || k === "marginal_nll") ? '<p class="caption">Sample-only predictors and duplicate-site latent targets omit ambient continuous densities (–); ∞ marks zero-density rank-transport support mismatches. Row winners exclude the analytical Bayes Oracle reference.</p>' : pfnMode ? '<p class="caption"><i>m</i> gives joint query block size per task. Row winners exclude the analytical Grade-A Bayes Oracle reference.</p>' : ""}
    ${k === "iid" ? `<p class="caption">Equivalent i.i.d. size per seed. ×2 means two seeds passed at the same size. Fail means &lt; ${ladder.Exploratory}.</p>` : ""}`;
}

function orderedMethods(r, ids) {
  const values = ids.map((id) => ({ id, m: r.methods[id] }));
  if (!s.sort) return values;
  const value = (m) => m?.pfn && m[s.sort + "_infinite"] ? Infinity : measure(m, s.sort);
  return values.sort((a, b) => {
    const x = value(a.m), y = value(b.m);
    return x == null || y == null ? Number(x == null) - Number(y == null) : s.dir * (x - y);
  });
}
function columnHeaders(columns) {
  return Object.entries(columns).map(([key, title]) => {
    const order = s.dir === 1 ? "ascending" : "descending";
    const sorted = s.sort === key ? `aria-sort="${order}"` : "";
    const text = key === "evals" ? title : metricLabel(key, title);
    return `<th ${sorted}><button data-sort="${key}">${text}</button></th>`;
  }).join("");
}
function inspect(r, ids) {
  const k = s.metric,
    axis = k === "iid" ? "bias_ess" : k,
    best = winners(r, k);
  const columns = predictive()
    ? pred
    : {
        bias_ess: "Bias-ESS",
        bias_ess_per_s: "Bias-ESS/s",
        wall_s: "Wall s",
        bias_ess_per_1k_evals: "Bias-ESS/1k",
        evals: "Evals",
      };
  if (!predictive()) {
    for (const key of ["debiased_bias_ess", "mean_std_risk"])
      if (Object.values(r.methods).some((m) => measure(m, key) != null)) columns[key] = metrics[key];
  }
  const diagnostics = !predictive() && Object.values(r.methods).some((m) => m.max_rhat != null || m.divs != null || m.seeds?.diag_clean);
  if (diagnostics) Object.assign(columns, { max_rhat: "R̂", divs: "Div" });
  const data = orderedMethods(r, ids);
  const vs = data.filter(({ m }) => outcome(m, k) === "ok")
    .map(({ m }) => measure(m, axis)).filter(Number.isFinite);
  const lo = Math.min(0, ...vs),
    hi = Math.max(0, ...vs);
  const head = columnHeaders(columns);
  const body = data
    .map(({ id, m }) => {
      const v = measure(m, axis);
      const passed = outcome(m, k) === "ok";
      const dot =
        v == null || !passed
          ? ""
          : `<div class="dots ${passed ? "" : "bad"}" style="--value:${(100 * (v - lo)) / (hi - lo || 1)}%"></div>`;
      const scores = Object.keys(columns)
        .map((key) => {
          if (predictive() && !m?.predictive && key in pred)
            return key === "elpd" ? '<td colspan="5" class="missing">No prediction</td>' : "";
          if (!(m?.evals > 0) && [byEval, "evals"].includes(key))
            return key === byEval ? '<td colspan="2" class="missing">No count</td>' : "";
          const evalNote =
            key === "evals" && m?.evals_source
              ? ' title="' +
                esc(
                  m.evals_source +
                    (m.median_density_evals > 0
                      ? ` · grad ${fmt(m.median_grad_evals, "evals")} + density ${fmt(m.median_density_evals, "evals")}`
                      : ""),
                ) +
                '"'
              : "";
          return `<td class="${key === k ? (best.has(id) ? "val" : "active") : ""}"${evalNote}>${number(m, key)}</td>`;
        })
        .join("");
      return `<tr class="${s.engine === id ? "selected" : ""}"><th scope="row">${esc(engineName(id))}${status(m)}${outcome(m) === "incomplete" ? ' <small class="flag">Incomplete (legacy)</small>' : ""}</th>
      <td class="axis">${dot}</td>${scores}${diagnostics ? `<td class="${m?.gate === false ? "alert" : ""}">${m?.gate == null ? "–" : m.gate ? "Clean" : "Warning"}</td>` : ""}${predictive()
        ? `<td class="${passed ? "" : "alert"}">${outcomeLabels[outcome(m, k)]}</td>`
        : `<td class="${passed ? "" : "alert"}" title="Median n_rel ${esc(m?.median_n_rel ?? "unavailable")}">${iidLabel(m)}</td>
      <td>${outcome(m) === "ok" ? esc(m?.worst_group ?? "–") : "—"}</td>`}</tr>`;
    })
    .join("");
  const route = kernel(r.methods.numenomics);
  return `<section id="inspect" aria-live="polite"><div class="heading">
    <h2 title="${esc(r.target)}">${esc(label(r))} ${r.dim ? "<i>(d = " + esc(r.dim) + ")</i>" : ""}
      <span class="meta">${esc(laneName(r.lane))} · ${esc(group(r))}</span></h2>
    ${route ? '<span class="caption">Cascade kernel &nbsp; <strong>' + esc(route) + "</strong></span>" : ""}</div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th>
    <th class="axis"><div class="scale"><span>${fmt(lo, axis)}</span><b>${metricLabel(axis, columns[axis])}</b><span>${fmt(hi, axis)}</span></div></th>
    ${head}${diagnostics ? "<th>Diagnostics</th>" : ""}${predictive() ? "<th>Status</th>" : "<th>Equivalent i.i.d. size ↑</th><th>Worst group</th>"}</tr></thead><tbody>${body}</tbody></table></div></section>`;
}

function diagnosticTable(rs) {
  const format = (interval) => {
    if (!interval) return "—";
    const pct = (x) => (100 * x).toFixed(1) + "%";
    const { k, n, rate, low, high } = interval;
    return `${k}/${n} · ${pct(rate)} <span class="ci">[${pct(low)}, ${pct(high)}]</span>`;
  };
  const body = engines(rs).map((id) => {
    const h = EvalResults.diagnosticHealth(rs.map((r) => r.methods[id]));
    if (!h.runs) return "";
    return `<tr><th scope="row">${esc(engineName(id))}</th><td>${h.warnings}</td>
      <td>${h.runs - h.clean - h.warnings}</td><td>${format(h.all)}</td><td>${format(h.amongClean)}</td></tr>`;
  }).join("");
  if (!body) return "";
  return `<div class="heading"><h2>Diagnostic health</h2><span class="caption">All displayed targets · nominal 95% Wilson intervals</span></div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th><th>Warnings</th><th>Unmeasured</th>
    <th>Unwarned discrepancies / all runs</th><th>Among clean runs</th></tr></thead><tbody>${body}</tbody></table></div>
    <p class="caption">Clean runs have R̂ ≤ 1.05 and zero reported divergences, or Pareto k̂ ≤ 0.5 for importance weights.
    A clean run below Exploratory or with Bias-ESS ≤ 2 counts as an unwarned discrepancy. Intervals are descriptive because runs share targets.</p>`;
}

function inspectorDetails(r, ids) {
  const data = orderedMethods(r, ids).filter(({ m }) => outcome(m) === "ok");
  const fields = {
    compile_s: "Compile (s)", jit_s: "JIT (s)", warmup_s: "Warmup (s)", sampling_s: "Sampling (s)",
    warmup_evals: "Warmup evals", sampling_evals: "Sampling evals", worst_bias_share: "Worst bias share",
  };
  const keys = Object.keys(fields).filter((k) => data.some(({ m }) => Number.isFinite(m[k])));
  const costs = !keys.length ? "" : `<div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th>
    ${keys.map((k) => `<th>${fields[k]}</th>`).join("")}</tr></thead><tbody>
    ${data.map(({ id, m }) => `<tr><th scope="row">${esc(engineName(id))}</th>
      ${keys.map((k) => `<td>${fmt(m[k], k.endsWith("evals") ? "evals" : k)}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div>`;
  const runs = data.flatMap(({ id, m }) => (m.seeds?.diag_clean ?? []).map((flag, i) => {
    const seed = m.seeds;
    return `<tr><th scope="row">${esc(engineName(id))} · ${i + 1}</th><td>${fmt(seed.max_rhat?.[i])}</td>
      <td>${fmt(seed.divs?.[i], "divs")}</td><td>${fmt(seed.pareto_k?.[i])}</td><td>${fmt(seed.kish_ess?.[i], "bias_ess")}</td>
      <td>${esc(seed.rung?.[i] ?? "—")}</td><td>${fmt(seed.bias_ess?.[i], "bias_ess")}</td>
      <td>${flag == null ? "Unmeasured" : flag ? "Clean" : "Warning"}</td></tr>`;
  }));
  const detail = runs.length ? `<details><summary>Diagnostics by block</summary><div class="scroll"><table class="detail">
    <thead><tr><th class="left">Engine · block</th><th>R̂</th><th>Divergences</th><th>Pareto k̂</th><th>Kish ESS</th>
    <th>iid@n rung</th><th>Bias-ESS</th><th>Diagnostics</th></tr></thead><tbody>${runs.join("")}</tbody></table></div></details>` : "";
  return costs + detail + charts.riskForest(data);
}

function accelerator(rs) {
  const k = s.metric;
  const pairs = rs.map((r) =>
    Object.entries(r.methods)
      .reverse()
      .map(([id, m]) => ({ r, id, m })),
  );
  const all = pairs.flat(),
    top = Math.max(0, ...all.map(({ m }) => measure(m, k)).filter(Number.isFinite));
  const keys = Object.keys(gpu).filter((key) => all.some(({ m }) => measure(m, key) != null));
  const target = (r) =>
    esc(label(r)) + "<small>" + esc(group(r)) + (r.dim ? " · <i>d</i> = " + esc(r.dim) : "") + "</small>";
  const engine = ({ id, m }) =>
    esc(engineName(id)) + status(m) + "<small>" + esc(m.precision?.toUpperCase()) + "</small>";
  const compare = (key) =>
    `<th class="${key === k ? "metric" : ""}"><button data-gpu="${key}">${metricLabel(key, gpu[key])}</button></th>`;
  const result = (m, key) => `<td class="${key === k ? "metric" : ""}">${number(m, key)}</td>`;
  const table = narrowGPU.matches
    ? `<table class="gpu transposed"><thead><tr><th rowspan="2" class="left">Measure</th>
    ${pairs.map((p) => `<th colspan="${p.length}">${target(p[0].r)}</th>`).join("")}</tr>
    <tr>${all.map((a) => "<th>" + engine(a) + "</th>").join("")}</tr></thead>
    <tbody>${keys.map((key) => "<tr>" + compare(key) + all.map((a) => result(a.m, key)).join("") + "</tr>").join("")}</tbody>`
    : `<table class="gpu"><thead><tr><th class="left">Target</th><th class="left">Engine</th>${keys.map(compare).join("")}</tr></thead>
    ${pairs
      .map(
        (p) =>
          "<tbody>" +
          p
            .map(
              (a, i) => `<tr>${i ? "" : '<th rowspan="' + p.length + '">' + target(a.r) + "</th>"}
      <th scope="row">${engine(a)}</th>${keys.map((key) => result(a.m, key)).join("")}</tr>`,
            )
            .join("") +
          "</tbody>",
      )
      .join("")}`;
  const bars = pairs
    .map(
      (p) => `<div class="pair"><p><strong>${esc(label(p[0].r))}</strong></p>
    ${p.map(({ id, m }) => `<p>${esc(engineName(id))}<b>${number(m, k)}</b></p><i style="--value:${(100 * (measure(m, k) ?? 0)) / (top || 1)}%"></i>`).join("")}</div>`,
    )
    .join("");
  const pct = (v) => (Number.isFinite(v) ? (100 * v).toFixed(1) + "%" : "–");
  return `<div class="scroll">${table}</table></div>
    <div class="heading"><h2>${metricLabel(k, gpu[k])} by target</h2><span class="caption">Linear scale from 0 to ${fmt(top, k)} · ${lower.includes(k) ? "Lower" : "Higher"} is better</span></div>
    <div class="paired">${bars}</div>
    <div class="heading"><h2>Moment tests</h2><span class="caption">Pass rates across time budgets</span></div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Target</th><th class="left">Engine</th>
    <th>Completed ↑</th><th>S<sub>exp</sub> (τ ≤ 0.25) ↑</th><th>S<sub>std</sub> (τ ≤ 0.10) ↑</th></tr></thead>
    ${pairs
      .map(
        (p) =>
          "<tbody>" +
          p
            .map(
              ({
                r,
                id,
                m,
              }) => `<tr><th scope="row">${esc(label(r))}</th><td class="left">${esc(engineName(id))}</td>
      <td>${esc(m.ok)}</td><td>${pct(m.s_exploratory)}</td><td>${pct(m.s_standard)}</td></tr>`,
            )
            .join("") +
          "</tbody>",
      )
      .join("")}</table></div>
    ${diagnosticTable(rs)}
    <details><summary>GPU measures</summary><p>Each engine uses the precision shown beside its name. The GPU tests compare moment errors with reference values.
    Bulk and tail ESS report minima across coordinates. Split R̂ reports the maximum.</p></details>`;
}

function protocol() {
  if (predictive()) return `<p class="caption method">Held-out scores use recorded predictions. Incomplete legacy cells may contain fewer seeds. Posterior diagnostics do not affect these scores.</p>`;
  const ladder = rowLadder(rows.filter((r) => r.suite === s.suite && r.lane === s.lane));
  const nFmt = ladder.Precision.toLocaleString("en-US");
  return `<p class="caption method">Diagnostic warnings and iid@n results leave measured scores unchanged.</p>
    <details><summary>Equivalent i.i.d. size and Bias-ESS</summary>
    <p>Referee v2 compares one ${nFmt}-draw run with <i>n</i> exact i.i.d. draws. At α = 0.05, a run passes iid@<i>n</i> if all five discrepancies fall at or below their conformal 1 − α/5 quantiles under the empirical null. A pass means the test could not distinguish the run from that sample.</p>
    <p>The discrepancies measure whitened mean distance (T₁), rank-Gaussian copula error (T₂), maximum sliced W₁ over 64 directions (T₃), asinh-MMD² (T₄) and mode, radial or neck mass error (T₅).</p>
    <p>The test labels give the largest passing size. Precision means iid@${ladder.Precision}, Standard iid@${ladder.Standard}, Intermediate iid@${ladder.Intermediate} and Exploratory iid@${ladder.Exploratory}. Fail means &lt; ${ladder.Exploratory} and sets <i>n</i><sub>rel</sub> to 0. ×<i>k</i> counts seeds at the same size. For shorter runs, the referee caps <i>n</i><sub>rel</sub> at the actual draw count. Hover over a cell to see the median across seeds.</p>
    <p>Bias-ESS takes the minimum across 64 hidden functionals. For each one, the referee divides its reference variance by the mean squared error estimated across seeds with two independent reference halves. The score cannot exceed ${nFmt}. The worst group contains the limiting functional.</p>
    <p>Debiased Bias-ESS selects the worst functional on all other blocks, averages its held-out standardized risk, then inverts that average. It measures the selected functional’s risk. Mean standardized risk averages across all 64 functionals.</p>
    <p>Rates use median wall time or median evaluations in thousands. Only the raw wall time winner needs every seed at iid@${ladder.Intermediate} or higher with no diagnostic warning.</p>
    </details>`;
}
function backendTags(m) {
  const values = [...new Set([m?.backend, m?.hardware_used].filter(Boolean))];
  return values.map((value) => `<small class="backend">${esc(value)}</small>`).join("");
}
function sbiInspect(r, ids) {
  const k = s.metric,
    best = winners(r, k);
  const columns = {
    energy_score: "Energy",
    es_skill: "Skill",
    heldout_log_q: "Log q",
    ref_c2st: "C2ST",
    coverage_90: "90% cov",
    sbc_ks_stat: "SBC KS",
    train_s: "Train s",
    infer_ms: "ms/obs",
    ...(k === "total_wall_k1000_s" || !r.unavailable.includes("total_wall_k1000_s") ? { total_wall_k1000_s: "1k obs (s)" } : {}),
  };
  const data = orderedMethods(r, ids);
  const vs = data.map(({ m }) => measure(m, k)).filter(Number.isFinite);
  const format = scoreFormat(r, k, best, vs);
  const lo = Math.min(...(vs.length ? vs : [0])),
    hi = Math.max(...(vs.length ? vs : [1]));
  const head = columnHeaders(columns);
  const body = data
    .map(({ id, m }) => {
      const v = measure(m, k);
      const dot =
        v == null
          ? ""
          : `<div class="dots ${certified(m) ? "" : "bad"}" style="--value:${(100 * (v - lo)) / (hi - lo || 1)}%"></div>`;
      const scores = Object.keys(columns)
        .map((key) => `<td class="${key === k ? (best.has(id) ? "val" : "active") : ""}">${number(m, key, key === k ? format : fmt)}</td>`)
        .join("");
      const stLabel = sbiStatus(m, k);
      return `<tr data-engine="${esc(id)}" class="${s.engine === id ? "selected" : ""}"><th scope="row">${esc(engineName(id))}${status(m)} ${backendTags(m)}</th>
      <td class="axis">${dot}</td>${scores}<td class="${certified(m) ? "" : "alert"}">${stLabel}</td></tr>`;
    })
    .join("");
  const schemaText = [
    r.obs_dim ? "y ∈ ℝ^" + r.obs_dim : "",
    r.obs_kind === "exchangeable_set" ? "exchangeable set" : r.obs_kind === "sequence_1d" ? "1D series" : "dense vector",
    r.bounded ? "bounded support" : "unbounded ℝ^d",
  ]
    .filter(Boolean)
    .join(" · ");
  return `<section id="inspect" aria-live="polite"><div class="heading">
    <h2 title="${esc(r.target)}">${esc(label(r))} ${r.dim ? "<i>(d = " + esc(r.dim) + ")</i>" : ""}
      <span class="meta">${esc(r.lane)} · ${esc(group(r))}</span></h2>
    <span class="caption">${esc(schemaText)} · All ${ids.length} engines</span></div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th>
    <th class="axis"><div class="scale"><span>${fmt(lo, k)}</span><b>${metricLabel(k, columns[k])}</b><span>${fmt(hi, k)}</span></div></th>
    ${head}<th>Status</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}
function sbiProtocol({ protocol: p, track }) {
  const count = (n) => esc(n.toLocaleString("en-US"));
  const bank = [
    p.n_sim && `<i>N</i> = ${count(p.n_sim)} simulation pairs`,
    p.n_eval && `${count(p.n_eval)} held-out observations`,
    p.n_draws && `${count(p.n_draws)} posterior draws per observation`,
    p.n_ref_cases && `${count(p.n_ref_cases)} reference cases where available`,
  ].filter(Boolean);
  function describe(value) {
    if (Array.isArray(value)) return value.map(describe).join(", ");
    if (value && typeof value === "object")
      return Object.entries(value).map(([k, v]) => k.replaceAll("_", " ") + " " + describe(v)).join(", ");
    return String(value);
  }
  const settings = [
    ["Timeout policy", p.timeout_policy],
    ["Oracle polisher", p.oracle_polisher],
    ["Tiers", p.tiers],
  ]
    .filter(([, value]) => value != null)
    .map(([name, value]) => `<b>${name}</b> ${esc(describe(value))}`);
  return `<details><summary>Paired frozen simulation banks and proper scoring</summary>
    ${bank.length ? `<p>${bank.join(" · ")}</p>` : ""}
    ${settings.length ? `<p>${settings.join(" · ")}</p>` : ""}
    <p>Each estimator uses the same frozen simulation bank for a given task. Simulator-only SBI exposes the bank, parameter support bounds and observation schema.</p>
    <p>Training time is in seconds. Inference time is in milliseconds per observation. Where reported, the 1,000-observation cost combines training and inference at that workload.</p>
    <p>Energy skill is 1 − ES / ES<sub>prior</sub>. The prior-only control supplies the baseline and is excluded from Best. Held-out log <i>q</i> scores the density at the true parameters when available. Reference C2ST compares posterior draws to reference draws (0.500 is indistinguishable).</p>
    <p>Ridge Gaussian fits a conditional Gaussian by polynomial ridge regression.${track === "amortized" ? " The + suffix marks estimators polished with a joint log-density oracle. Prism raw uses no oracle." : ""}</p>
    </details>`;
}
function summaryPlot(rs, ids) {
  const interactive = s.suite >= 3;
  const logScale = charts.isLogScale(s.metric);
  const title = metricLabel(s.metric, metricChoices()[s.metric]);
  const hint = interactive ? " Select an engine to show its column." : "";
  return `<div class="summary">
    <div class="plot-title"><span>${title} · ${rs.length} targets · ${ids.length} engines</span>
      <span class="legend">${logScale ? "Log scale" : "Linear scale"} &nbsp; │ Target &nbsp; ━ Interquartile range &nbsp; ◆ Median</span>
      <button id="summary" aria-expanded="${s.summary}" aria-controls="spine-svg">${s.summary ? "Hide" : "Show"} summary plot</button></div>
    <svg id="spine-svg" role="${interactive ? "group" : "img"}" aria-label="${title} across ${suites[s.suite]} targets.${hint}" ${s.summary ? "" : "hidden"}></svg></div>`;
}
function sbi(rs) {
  const all = engines(rs);
  const preferred = s.sbiView === "amortized" ? amortPreferred : sbiPreferred;
  const ids = [...new Set([...preferred.filter((id) => all.includes(id)), ...all])];
  const size = pageSize();
  const index = ids.indexOf(s.engine);
  const start = Math.floor((index >= 0 ? index : s.offset) / size) * size;
  s.offset = start;
  const shown = ids.slice(start, start + size);
  const pager = `<nav class="pager" aria-label="Contender columns">
    <span>Contenders</span>
    <button data-page="prev" aria-label="Previous contenders" aria-disabled="${!start}">Prev</button>
    <span aria-live="polite">${start + 1}–${start + shown.length} of ${ids.length}</span>
    <button data-page="next" aria-label="Next contenders" aria-disabled="${start + size >= ids.length}">Next</button>
  </nav>`;
  const r = rs.find((row) => row.target === s.target) ?? rs[0];
  s.target = r.target;
  const summary = summaryPlot(rs, ids);
  return summary + pager + matrix(rs, shown) + sbiInspect(r, ids) + sbiProtocol(r);
}
function pfnInspect(r, ids) {
  const k = s.metric,
    best = winners(r, k);
  const columns = {
    energy_score: "Energy",
    joint_nll: "Joint NLL",
    marginal_crps: "Marg CRPS",
    marginal_nll: "Marg NLL",
    ...(r.has_decision ? { decision_crps: "Decision CRPS" } : {}),
    ...(r.grade === "A" ? { excess_nll: "Excess NLL" } : {}),
    coverage_90: "90% cov",
    infer_ms: "ms/task",
  };
  const data = orderedMethods(r, ids);
  const vs = data.map(({ m }) => measure(m, k)).filter(Number.isFinite);
  const lo = Math.min(...(vs.length ? vs : [0])),
    hi = Math.max(...(vs.length ? vs : [1]));
  const head = columnHeaders(columns);
  const body = data
    .map(({ id, m }) => {
      const v = measure(m, k);
      const dot =
        v == null
          ? ""
          : `<div class="dots ${certified(m) ? "" : "bad"}" style="--value:${(100 * (v - lo)) / (hi - lo || 1)}%"></div>`;
      const scores = Object.keys(columns)
        .map((key) => `<td class="${key === k ? (best.has(id) ? "val" : "active") : ""}">${number(m, key)}</td>`)
        .join("");
      const provLabel =
        m?.status === "skipped"
          ? m.skip_reason === "grade_a_only"
            ? "Grade-A only"
            : "Continuous only"
          : m?.provenance === "trained_under_meter"
            ? "Metered"
            : m?.provenance === "inference_with_supplied_artifact"
              ? "Pretrained"
              : "Analytic";
      return `<tr class="${s.engine === id ? "selected" : ""}"><th scope="row">${esc(engineName(id))}${status(m)}${outcome(m) === "incomplete" ? ' <small class="flag">Incomplete (legacy)</small>' : ""}</th>
      <td class="axis">${dot}</td>${scores}<td class="${certified(m) ? "" : "alert"}">${esc(provLabel)}</td></tr>`;
    })
    .join("");
  const metaText = [
    r.n_context ? "n = " + r.n_context + " context" : "",
    r.dim ? "m = " + r.dim + " queries" : "",
    r.feature_dim ? "p = " + r.feature_dim + " features" : "",
    r.grade && r.grade !== "blind" ? "Grade " + r.grade : "raw-table discovery",
    r.k ? "K = " + r.k + " paired tasks" : "",
  ]
    .filter(Boolean)
    .join(" · ");
  return `<section id="inspect" aria-live="polite"><div class="heading">
    <h2 title="${esc(r.target)}">${esc(label(r))} ${r.dim ? "<i>(m = " + esc(r.dim) + ")</i>" : ""}
      <span class="meta">${esc(r.lane)} · ${esc(group(r))}</span></h2>
    <span class="caption">${esc(metaText)}</span></div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th>
    <th class="axis"><div class="scale"><span>${fmt(lo, k)}</span><b>${metricLabel(k, columns[k] ?? pfnMetrics[k])}</b><span>${fmt(hi, k)}</span></div></th>
    ${head}<th>Provenance</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}
function pfnProtocol() {
  const draws = current.data.pfn_ppd?.provenance?.draws ?? current.data.draws;
  return `<details><summary>Epistemic PFN, joint predictive laws and external baselines</summary>
    <p>Standard tabular foundation models predict marginal response distributions independently for each query row, discarding shared epistemic parameter uncertainty across a test block. <code>NumenomicsPFN</code> (<code>numenomics-sbi</code>) conditions analytically and via Laplace/importance quadrature on visible context observations, emitting both a continuous elliptical-mixture process (with an 80/20 protected learned residual) and an anchored 2<sup>24</sup>-ticket dyadic De Finetti law (<code>NumenomicsPFNDyadic</code>).</p>
    <p>On <b>Declared structural</b> families, structural priors, likelihood families and media lag designs are visible to Bayesian and HMC solvers while external tabular foundation models (<code>TabPFN v2</code>, <code>TabPFN Balanced</code>, <code>EpICL</code>, <code>NGBoost</code>) condition on the visible feature matrix or media lag histories under supplied pretrained checkpoints. Four families include counterfactual policy linear contrasts (cumulative interrupted-series lift, simplex-donor synthetic control and adstock-Hill media ROAS).</p>
    <p>On <b>Blind discovery</b> families, group identifiers, timestamps and structural tags are stripped so every contender receives identical scrambled raw tables. <code>NumenomicsPFNAuto</code> performs context-only Bayesian model averaging across conjugate ridge, stationary and polynomial-interaction Gaussian processes, lattice-clock AR(1) regression kernels and heteroscedastic Student-<i>t</i><sub>3</sub> scale banks.</p>
    <p>Energy score${draws ? " (from " + esc(draws) + " joint predictive draws)" : ""} and joint negative log-likelihood per query response evaluate joint predictions. Marginal CRPS and 90% central interval coverage evaluate one-dimensional marginals. Compact rank transport (<code>TabPFN Balanced</code>) preserves all 5,000 native TabPFN marginals exactly while coupling shared quantile strata; when coupling strength reaches 1, incompatible strata assign zero joint density (shown as ∞).</p>
    </details>`;
}
function pfn(rs) {
  const ids = engines(rs);
  const r = rs.find((row) => row.target === s.target) ?? rs[0];
  s.target = r.target;
  const summary = summaryPlot(rs, ids);
  return charts.forest(rs, r.target) + summary + matrix(rs, ids) + pfnInspect(r, ids) + pfnProtocol();
}
function cpu(rs) {
  const ids = engines(rs);
  const shown =
    s.metric === byEval ? ids.filter((id) => rs.some((r) => measure(r.methods[id], byEval) != null)) : ids;
  const r = rs.find((r) => r.target === s.target) ?? rs[0];
  s.target = r.target;
  const summary = predictive() ? "" : summaryPlot(rs, ids);
  const bnn = predictive()
    ? `<div class="heading"><h2>ELPD vs calibration error <i>· ${esc(label(r))}</i></h2>
    <span class="caption">Higher ELPD to the right · Lower ECE at the top</span></div>
    <div class="scroll"><svg id="bnn-svg" role="img" aria-label="Held-out ELPD versus expected calibration error"></svg></div>`
    : "";
  return (
    summary +
    (shown.length ? matrix(rs, shown) : '<p class="note">No engine reported evaluation counts.</p>') +
    bnn +
    inspect(r, ids) +
    (predictive() ? "" : inspectorDetails(r, ids) + diagnosticTable(rs)) +
    protocol()
  );
}
const versionMetrics = {
  bias_ess: "Bias-ESS",
  debiased_bias_ess: "Debiased Bias-ESS",
  bias_ess_per_s: "Bias-ESS/s",
  bias_ess_per_1k_evals: "Bias-ESS/1k evals",
  wall_s: "Wall time (s)",
  evals: "Evaluations",
};
const versionScopes = [
  ["all", "All targets"],
  ["cpu-1", "cpu-1"],
  ["cpu-4", "cpu-4"],
  ["applied", "Applied & BNN"],
  ["posteriordb", "posteriordb"],
];
function filterVersionRows(all) {
  if (s.verScope === "cpu-1") return all.filter((r) => r.suite === 0 && r.lane === "cpu-1");
  if (s.verScope === "cpu-4") return all.filter((r) => r.suite === 0 && r.lane === "cpu-4");
  if (s.verScope === "applied") return all.filter((r) => r.suite === 1);
  if (s.verScope === "posteriordb") return all.filter((r) => r.split === "posteriordb" || r.split === "posteriordb_holdout");
  return all;
}
function versionFlag(cell) {
  if (!cell) return '<span class="flag">—</span>';
  const map = {
    silent_fail: ["†", "Silent accuracy failure (Bias-ESS ≤ 2)"],
    abstain: ["‡", "Abstained"],
    timeout: ["⏱", "Timed out"],
    crash: ["!", "Execution error"],
  };
  const item = map[cell.status];
  return item ? `<span class="flag" title="${esc(item[1])}">${item[0]}</span>` : '<span class="flag">—</span>';
}
function versionCellText(cell, k) {
  if (!cell) return '<span class="flag">—</span>';
  const v = EvalResults.versionMeasure(cell, k);
  if (v == null) return versionFlag(cell);
  const silent = cell.status === "silent_fail" ? ' <sup class="flag" title="Silent accuracy failure (Bias-ESS ≤ 2)">†</sup>' : "";
  const partial = cell.ok_seeds < cell.n_seeds ? ` <small class="flag">${cell.ok_seeds}/${cell.n_seeds}</small>` : "";
  return fmt(v, k) + silent + partial;
}
function versionsPage() {
  const cv = current.data.cascade_versions;
  if (!cv?.versions?.length) return '<p class="note">No Cascade version comparison data in this release.</p>';
  const versions = cv.versions;
  const latestId = cv.latest ?? versions[versions.length - 1].id;
  const allRows = cv.targets ?? [];
  const rs = filterVersionRows(allRows);
  const k = Object.hasOwn(versionMetrics, s.verMetric) ? s.verMetric : "bias_ess";
  const lowerBetter = k === "wall_s" || k === "evals";
  const rowKey = (r) => `${r.lane}/${r.split}/${r.target}`;
  const selected = rs.find((r) => rowKey(r) === s.verTarget) ?? rs[0];
  if (selected) s.verTarget = rowKey(selected);

  const summaryRows = versions.map((v) => {
    const sm = v.summary ?? {};
    const isLatest = v.id === latestId;
    const rel = sm.rel_nutpie != null
      ? `${sm.rel_nutpie.toFixed(2)}× <small>(${sm.rel_nutpie_wins}/${sm.rel_nutpie_total})</small>`
      : "–";
    const lanes = [
      sm.cpu1_rel_nutpie != null && `cpu-1 ${sm.cpu1_rel_nutpie.toFixed(2)}×`,
      sm.cpu4_rel_nutpie != null && `cpu-4 ${sm.cpu4_rel_nutpie.toFixed(2)}×`,
    ].filter(Boolean).join(" · ") || "–";
    return `<tr class="${isLatest ? "hero-row" : ""}">
      <th scope="row"><strong>${esc(v.label ?? v.id)}</strong>${v.git_sha ? ` <code>${esc(v.git_sha)}</code>` : ""}</th>
      <td>${sm.complete_ok ?? 0}/${sm.complete_total ?? 0}</td>
      <td>${sm.diag_clean_ok ?? 0}/${sm.diag_clean_total ?? 0}</td>
      <td>${sm.median_bias_ess != null ? fmt(sm.median_bias_ess, "bias_ess") : "–"}</td>
      <td>${rel}</td>
      <td class="left">${esc(lanes)}</td>
      <td>${sm.applied_reliable ?? 0}/${sm.applied_total ?? 0}</td>
      <td>${sm.median_wall_s != null ? fmt(sm.median_wall_s, "wall_s") + " s" : "–"}</td>
      <td>${sm.median_evals != null ? fmt(sm.median_evals, "evals") : "–"}</td>
    </tr>`;
  }).join("");

  const scopeButtons = versionScopes
    .map(([id, title]) => button("verscope", id, title, s.verScope === id))
    .join("");
  const metricOptions = Object.entries(versionMetrics)
    .map(([id, title]) => `<option value="${esc(id)}" ${id === k ? "selected" : ""}>${esc(title + (id === "wall_s" || id === "evals" ? " ↓" : " ↑"))}</option>`)
    .join("");
  const toolbarHtml = `<div class="toolbar">
    <div class="lanes" role="group" aria-label="Target group">${scopeButtons}</div>
    <div class="controls">
      <label class="metric"><span>Metric</span><select id="ver-metric" aria-label="Version comparison metric">${metricOptions}</select></label>
      <button id="summary" type="button" aria-pressed="${s.summary}">${s.summary ? "Hide strip" : "Show strip"}</button>
    </div>
  </div>`;

  const stripHtml = s.summary
    ? `<section class="plot"><div class="heading"><h2>Version progression <i>· ${esc(versionMetrics[k])}</i></h2>
      <span class="caption">Dashed line shows nutpie median across the ${rs.length} targets shown</span></div>
      <div class="scroll"><svg id="versions-svg" role="img" aria-label="Cascade version comparison across targets"></svg></div></section>`
    : "";

  const headCols = versions
    .map((v) => `<th class="${v.id === latestId ? "hero" : ""}">${esc(v.label ?? v.id)}</th>`)
    .join("");
  const bodyRows = rs.map((r) => {
    const key = rowKey(r);
    const vals = versions
      .map((v) => ({ id: v.id, val: EvalResults.versionMeasure(r.versions?.[v.id], k) }))
      .filter((x) => x.val != null);
    const bestVal = vals.length
      ? (lowerBetter ? Math.min(...vals.map((x) => x.val)) : Math.max(...vals.map((x) => x.val)))
      : null;
    const cells = versions.map((v) => {
      const cell = r.versions?.[v.id];
      const val = EvalResults.versionMeasure(cell, k);
      const isBest = val != null && bestVal != null && Math.abs(val - bestVal) <= Math.max(1e-9, Math.abs(bestVal) * 1e-6);
      const cls = [
        v.id === latestId ? "hero" : "",
        isBest ? "win" : "",
        s.verTarget === key && s.verId === v.id ? "focused" : "",
      ].filter(Boolean).join(" ");
      return `<td class="${cls}"><button class="cell" data-vertarget="${esc(key)}" data-verid="${esc(v.id)}">${versionCellText(cell, k)}</button></td>`;
    }).join("");
    const nutText = versionCellText(r.nutpie, k);
    return `<tr class="${s.verTarget === key ? "chosen" : ""}">
      <th scope="row" class="target"><button data-vertarget="${esc(key)}">${esc(label(r))}${r.dim ? ` <i>(${r.dim}D)</i>` : ""}</button>
        <span class="meta">${esc(r.lane)} · ${esc(group(r))}</span></th>
      ${cells}
      <td class="ref-col">${nutText}</td>
    </tr>`;
  }).join("");

  let detailHtml = "";
  if (selected) {
    const detailRows = [
      ...versions.map((v) => ({ label: v.label ?? v.id, sha: v.git_sha, cell: selected.versions?.[v.id], hero: v.id === latestId })),
      ...(selected.nutpie ? [{ label: "nutpie", sha: null, cell: selected.nutpie, ref: true }] : []),
    ].map(({ label: name, sha, cell, hero, ref }) => {
      const seeds = (cell?.seed_bias_ess ?? []).map((v, idx) => {
        const st = cell?.seed_status?.[idx];
        if (st && st !== "ok") return st;
        return v != null ? fmt(v, "bias_ess") : "–";
      }).join(", ") || "–";
      return `<tr class="${hero ? "hero-row" : ref ? "ref-row" : ""}">
        <th scope="row">${esc(name)}${sha ? ` <code>${esc(sha)}</code>` : ""}</th>
        <td>${cell ? esc(cell.status) : "–"}</td>
        <td>${cell ? `${cell.ok_seeds}/${cell.n_seeds}` : "–"}</td>
        <td>${cell?.bias_ess != null ? fmt(cell.bias_ess, "bias_ess") : "–"}</td>
        <td>${cell?.debiased_bias_ess != null ? fmt(cell.debiased_bias_ess, "debiased_bias_ess") : "–"}</td>
        <td>${cell?.wall_s != null ? fmt(cell.wall_s, "wall_s") : "–"}</td>
        <td>${cell?.evals != null ? fmt(cell.evals, "evals") : "–"}</td>
        <td>${cell?.max_rhat != null ? fmt(cell.max_rhat, "max_split_rhat") : "–"}</td>
        <td>${cell?.divs != null ? fmt(cell.divs, "divs") : "–"}</td>
        <td class="left">${esc(cell?.kernel ?? "–")}</td>
        <td class="left seeds-col">${esc(seeds)}</td>
      </tr>`;
    }).join("");
    detailHtml = `<section id="inspect" aria-live="polite">
      <div class="heading"><h2>${esc(label(selected))}${selected.dim ? ` <i>(${selected.dim}D)</i>` : ""}
        <span class="meta">${esc(selected.lane)} · ${esc(group(selected))}</span></h2>
        <span class="caption">${cv.n_seeds ?? 8} paired blocks · ${cv.n_draws ?? 1000} draws</span></div>
      <div class="scroll"><table class="detail"><thead><tr>
        <th class="left">Version</th><th>Status</th><th>OK seeds</th><th>Bias-ESS ↑</th><th>Debiased ↑</th>
        <th>Wall s ↓</th><th>Evals ↓</th><th>Max R̂ ↓</th><th>Divs ↓</th><th class="left">Route</th><th class="left">Block Bias-ESS</th>
      </tr></thead><tbody>${detailRows}</tbody></table></div></section>`;
  }

  return `<section class="versions-summary">
    <div class="heading"><h2>Cascade version progression</h2>
      <span class="caption">Same ${cv.n_seeds ?? 8}-block PC evaluation suite (${allRows.length} target-lane pairs, paired block-by-block with nutpie)</span></div>
    <div class="scroll"><table class="detail"><thead><tr>
      <th class="left">Version</th><th>Completion</th><th>Diag health</th><th>Median Bias-ESS ↑</th>
      <th>÷ nutpie ↑</th><th class="left">By lane</th><th>Applied &amp; BNN</th><th>Median wall ↓</th><th>Median evals ↓</th>
    </tr></thead><tbody>${summaryRows}</tbody></table></div>
  </section>
  ${toolbarHtml}
  ${stripHtml}
  <section class="matrix-section">
    <div class="heading"><h2>Per-target comparison</h2>
      <span class="caption">† silent failure (Bias-ESS ≤ 2) · ‡ abstained · ⏱ timeout · ! crash</span></div>
    <div class="scroll"><table class="matrix"><thead><tr>
      <th class="left">Target</th>${headCols}<th class="ref-col">nutpie</th>
    </tr></thead><tbody>${bodyRows}</tbody></table></div>
  </section>
  ${detailHtml}`;
}

function selectSuite(suite, lane) {
  const choices = lanesFor(suite);
  s = {
    ...state(), page: pillar(suite), suite,
    lane: choices.includes(lane) ? lane : choices[0],
    metric: suite >= 3 ? "energy_score" : "bias_ess",
  };
}
function render() {
  const nav = current.data.source_format === "apin_sota_bakeoff" ? navigation() : "";
  if (s.page === "overview") {
    $("main").innerHTML = nav + overview();
    return;
  }
  if (s.page === "versions") {
    $("main").innerHTML = nav + versionsPage();
    const cv = current.data.cascade_versions;
    if (s.summary && cv?.versions?.length) {
      const k = Object.hasOwn(versionMetrics, s.verMetric) ? s.verMetric : "bias_ess";
      charts.versionStrip($("versions-svg"), filterVersionRows(cv.targets ?? []), cv.versions, k, cv.latest);
    }
    return;
  }
  let rs = rows.filter((r) => r.suite === s.suite && r.lane === s.lane);
  if (s.suite >= 3) {
    const view = s.suite === 3 ? "sbiView" : "pfnView";
    if (!rs.some((r) => r.track === s[view])) s[view] = rs[0].track;
    rs = rs.filter((r) => r.track === s[view]);
    if (s.metric === "total_wall_k1000_s" && !hasCost(rs)) s.metric = "energy_score";
  } else if (predictive()) {
    if (rs.some((r) => r.split === "bnn")) rs = rs.filter((r) => r.split === "bnn");
    else s.metric = "bias_ess";
  }
  const open = $("main").querySelector("details")?.open;
  $("main").innerHTML = nav + toolbar(rs) +
    (s.suite === 4 ? pfn(rs) : s.suite === 3 ? sbi(rs) : s.suite === 2 ? accelerator(rs) : cpu(rs));
  if (open && $("main").querySelector("details")) $("main").querySelector("details").open = true;
  if (predictive())
    charts.scatter(
      $("bnn-svg"),
      rs.find((r) => r.target === s.target),
      s.engine,
    );
  else if (s.suite !== 2 && s.summary) charts.strip($("spine-svg"), rs, engines(rs), s.metric);
}
$("main").onchange = (ev) => {
  if (ev.target.id === "ver-metric") {
    s.verMetric = ev.target.value;
    render();
    $("ver-metric")?.focus({ preventScroll: true });
    return;
  }
  if (ev.target.id !== "metric") return;
  s.metric = ev.target.value;
  s.sort = null;
  render();
  $("metric").focus({ preventScroll: true });
};
$("main").onkeydown = (ev) => {
  if (ev.target.matches(".plot-row[role=button]") && ["Enter", " "].includes(ev.key)) {
    ev.preventDefault();
    ev.target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  }
};
$("main").onclick = (ev) => {
  const b = ev.target.closest("button, .plot-row[role=button]");
  if (!b || b.getAttribute("aria-disabled") === "true") return;
  const d = b.dataset;
  const page = d.destination ?? d.open;
  if (page) {
    if (s.page === page) return;
    if (page === "overview") s = state();
    else if (page === "versions") s = { ...state(), page: "versions" };
    else selectSuite(Math.min(...rows.filter((r) => pillar(r.suite) === page).map((r) => r.suite)));
  } else if (d.verscope) {
    if (d.verscope === s.verScope) return;
    s.verScope = d.verscope;
    s.verTarget = null;
    s.verId = null;
  } else if (d.vertarget || d.verid || d.ver) {
    if (d.vertarget) s.verTarget = d.vertarget;
    s.verId = d.verid ?? d.ver ?? null;
  } else if ("group" in d) {
    const g = EvalResults.reportGroups(rows)[Number(d.group)];
    selectSuite(g.suite, g.lane);
    s.target = g.targets[0].target;
    if (g.suite === 3) s.sbiView = g.track;
    if (g.suite === 4) s.pfnView = g.track;
  } else if ("suite" in d) {
    if (+d.suite === s.suite) return;
    selectSuite(+d.suite, s.lane);
  } else if (d.sbi || d.pfn) {
    if (b.getAttribute("aria-pressed") === "true") return;
    if (d.sbi) s.sbiView = d.sbi;
    else s.pfnView = d.pfn;
    s.offset = 0;
    s.engine = null;
    s.target = null;
    s.sort = null;
  } else if (d.page) {
    s.offset += d.page === "next" ? pageSize() : -pageSize();
    s.engine = null;
  } else if (d.lane || d.sealed) {
    s.lane = d.lane || d.sealed;
    s.offset = 0;
    s.engine = null;
    s.target = d.sealed ? rows.find((r) => r.lane === s.lane && r.split === "holdout").target : null;
  } else if (d.view) {
    if (b.getAttribute("aria-pressed") === "true") return;
    if (d.view === "predictive") {
      s.posterior = s.metric;
      s.metric = s.prediction ?? "elpd";
    } else {
      s.prediction = s.metric;
      s.metric = s.posterior ?? "bias_ess";
    }
    s.sort = null;
  } else if (d.target || d.engine) {
    s.target = d.target ?? s.target;
    s.engine = d.engine ?? null;
  } else if (d.sort) {
    s.dir = d.sort === s.sort ? -s.dir : lower.includes(d.sort) ? 1 : -1;
    s.sort = d.sort;
  } else if (d.gpu) s.metric = d.gpu;
  else if (b.id === "summary") s.summary = !s.summary;
  else return;
  const left = Array.from(document.querySelectorAll(".scroll"), (x) => x.scrollLeft);
  render();
  if (page || "group" in d) {
    const tab = document.querySelector(".sections [aria-pressed=true]");
    tab?.focus({ preventScroll: true });
    if (tab && tab.getBoundingClientRect().top < 0) tab.scrollIntoView({ block: "start" });
    return;
  }
  if (!("suite" in d))
    document.querySelectorAll(".scroll").forEach((el, i) => (el.scrollLeft = left[i] || 0));
  if (d.engine && (s.suite === 3 || b.matches(".plot-row"))) {
    document.querySelector(".matrix .focused .cell")?.focus();
    return;
  }
  const selector =
    d.sealed
      ? ".chosen .target button"
      : b.id
        ? "#" + b.id
        : Object.entries(d)
            .map(([k, v]) => "[data-" + k + '="' + CSS.escape(v) + '"]')
            .join("");
  const scope = b.closest(".matrix") && !d.sealed ? ".matrix " : "";
  document.querySelector(scope + selector)?.focus({ preventScroll: true });
};
function resizeViewer() {
  const active = document.activeElement;
  render();
  if (active.matches(".cell")) document.querySelector(".matrix .focused .cell")?.focus({ preventScroll: true });
  else if (active.dataset.page) document.querySelector(`[data-page="${active.dataset.page}"]`)?.focus({ preventScroll: true });
  else if (active.id) $(active.id)?.focus({ preventScroll: true });
}
compactSbi.onchange = () => {
  if (rows.length && s.suite === 3) resizeViewer();
};
narrowGPU.onchange = () => {
  if (rows.length && s.suite === 2) render();
};
new ResizeObserver(() => {
  if (s.page === "versions") {
    const svg = $("versions-svg");
    if (svg && svg.clientWidth && svg.clientWidth !== Number(svg.dataset.width)) resizeViewer();
    return;
  }
  if (rows.length && s.suite !== 2) {
    const svg = $("spine-svg") || $("bnn-svg");
    if (svg && svg.clientWidth && svg.clientWidth !== Number(svg.dataset.width)) resizeViewer();
  }
}).observe($("main"));

function archiveTable(data) {
  const body = data.summary
    .map(
      (q) => `<tr><th scope="row">${esc(q.label)}</th><td>${esc(q.headline)}</td>
    <td class="left">${esc(q.criterion)}</td><td class="left">${esc(q.sub)}</td></tr>`,
    )
    .join("");
  return `<div class="note"><b>Archived v0.3</b><span>These runs used self-diagnostics (R̂, divergences and bulk ESS). They predate Referee v2 and use a different scoring protocol.</span></div>
    <div class="heading"><h2>${esc(data.label)}</h2><span class="caption">${esc(data.rev)} · ${esc(data.date)} · ${esc(data.hardware_badge)}</span></div>
    <div class="scroll"><table class="detail archived"><thead><tr><th class="left">Measure</th><th>Result</th>
    <th class="left">Criterion</th><th class="left">Comparison</th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function recordTable(data) {
  const release = EvalResults.normalizeRelease(data);
  const body = release.paper_evals.targets
    .flatMap((r) =>
      Object.entries(r.methods).map(
        ([id, m]) =>
          `<tr><th scope="row">${esc(r.target)}</th><td class="left">${esc(engineName(id))}</td><td>${esc(m.status)}</td>
    <td>${fmt(m.apin?.primary_score, "score")}</td><td>${fmt(m.time_s, "wall_s")}</td><td>${fmt(m.evals, "evals")}</td>
    <td>${fmt(m.min_ess, "bias_ess")}</td><td>${fmt(m.max_rhat, "max_split_rhat")}</td><td>${fmt(m.divs, "evals")}</td></tr>`,
      ),
    )
    .join("");
  return `<div class="heading"><h2>Local apin results</h2><span>${esc(release.hardware)}</span></div>
    <div class="scroll"><table class="detail archived"><thead><tr><th class="left">Target</th><th class="left">Engine</th>
    <th>Status</th><th>Score ↑</th><th>Wall s ↓</th><th>Evals</th><th>Min ESS ↑</th><th>Max R̂ ↓</th><th>Divergences ↓</th></tr></thead>
    <tbody>${body}</tbody></table></div>`;
}
async function fetchText(path) {
  const response = await fetch("data/" + path);
  if (!response.ok) throw new Error("Could not load " + path + ".");
  return response.text();
}
const readPublished = (name) => fetchText("releases/" + name);
async function loadRelease(rev, file) {
  const request = ++version;
  $("error").hidden = true;
  $("download").disabled = true;
  const previous = { current, rows, s };
  try {
    const text = await (file ? file.text() : readPublished(rev + ".json"));
    if (request !== version) return;
    const data = await EvalResults.readRelease(text, file ? undefined : readPublished);
    if (request !== version) return;
    const archived = data.schema === 3 && !data.source_format && Array.isArray(data.summary);
    const dataset = archived ? [] : benchmarkRows(data);
    if (dataset.some((r) =>
      typeof r.target !== "string" || !Object.keys(r.methods).length ||
      Object.values(r.methods).some((m) => !m || typeof m !== "object")))
      throw new Error("Missing target or method results.");
    const table = dataset.length ? "" : archived ? archiveTable(data) : recordTable(data);
    current = { rev, data, text, file };
    rows = dataset;
    s = state();
    if (rows.length) {
      if (data.source_format !== "apin_sota_bakeoff") selectSuite(rows[0].suite);
      render();
    } else $("main").innerHTML = table;
    if (!file) publishedRev = rev;
    $("local").hidden = !file;
    $("filename").textContent = file?.name ?? "";
    $("source").textContent = file ? "Local file · " + file.name
      : [data.label, rev, data.date].filter(Boolean).join(" · ");
    $("release").querySelector('[value="local"]')?.remove();
    if (file) $("release").add(new Option(file.name, "local"));
    $("release").value = rev;
  } catch (error) {
    if (request !== version) return;
    ({ current, rows, s } = previous);
    $("error").hidden = false;
    $("error").textContent = file
      ? error.message.includes("quarantined")
        ? "This run contains quarantined shards. Choose a scored run."
        : "Choose a release bundle, apin run.json or benchmark JSON file."
      : "Could not load the release. Select it again to retry.";
    if (!current) $("main").textContent = "";
    $("release").value = current?.rev ?? "";
  } finally {
    if (request === version) $("download").disabled = !current;
  }
}
$("return").onclick = () => manifest ? loadRelease(publishedRev ?? manifest.default_rev) : start();
$("release").onchange = (ev) => loadRelease(ev.target.value);
$("load").onclick = () => $("file").click();
$("file").onchange = (ev) => {
  const file = ev.target.files[0];
  if (file) loadRelease("local", file);
  ev.target.value = "";
};
$("download").onclick = async () => {
  const { file, data, rev, text } = current;
  $("error").hidden = true;
  try {
    let source = !file && (data.prism_sbi || data.pfn_ppd || data.cascade_versions) ? EvalResults.serializeBundle(data) : text;
    if (!file && data.atlas?.cell_files) {
      const parts = await Promise.all(data.atlas.cell_files.map((path) => fetchText("releases/" + path)));
      source = EvalResults.restoreArchive(text, parts);
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([source], { type: "application/json" }));
    a.download = file?.name ?? rev + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch {
    $("error").hidden = false;
    $("error").textContent = "Could not download the full release. Try again.";
  }
};
async function start() {
  try {
    const request = version;
    manifest = JSON.parse(await fetchText("releases.json"));
    for (const r of manifest.releases) {
      const releaseLabel = r.label.split(" —")[0];
      const title = r.archived ? r.rev + " · " + releaseLabel : releaseLabel + " · " + r.date;
      $("release").add(new Option(title, r.rev));
    }
    if (request !== version) return;
    await loadRelease(manifest.default_rev);
  } catch {
    if (!current) $("main").textContent = "Release list unavailable. Inspect a local JSON file or reload to try again.";
  }
}
start();
