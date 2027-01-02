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
  pdb_diamonds: "Diamonds GLM",
  pdb_radon_variable_intercept_slope_noncentered: "Radon varying slopes",
  pdb_bym2_offset_only: "BYM2 spatial ICAR",
  pdb_varying_intercepts: "Varying intercepts logit",
  pdb_stochastic_volatility: "Stochastic volatility",
  pdb_roaches_zinb: "Roaches ZINB",
  pdb_r2d2m2_multilevel: "R2D2M2 multilevel",
  pdb_gdsem_heteroscedastic: "Heteroscedastic GDSEM",
  pdb_mv_regression_lkj: "Multivariate LKJ regression",
  pdb_multinomial_hier: "Hierarchical multinomial",
  friends_few_group_j4: "Few groups, J = 4",
  friends_gp_lengthscale_funnel: "GP length-scale funnel",
  friends_hmetad_sdt: "Hierarchical meta-d′",
  friends_ordinal_j5_k4: "Ordinal, J = 5, K = 4",
  friends_horseshoe_sparse: "Sparse horseshoe",
  friends_pk_ode_hier: "Pharmacokinetic ODE",
  friends_meas_error_missing: "Measurement error",
  friends_dyadic_network: "Dyadic network",
  friends_weibull_survival: "Weibull survival",
  friends_mrp_crossed_logistic: "MRP crossed logistic",
  friends_hmm_regime: "HMM regime switching",
  friends_bnn_xor_moons: "XOR moons",
  friends_breast_cancer_bnn: "Breast cancer",
  friends_digits_bnn: "Digits",
  bnn_sinusoidal_tanh3: "Sinusoid, 3 tanh",
  bnn_izmailov_tanh3: "Izmailov 1D, 3 tanh",
  bnn_regression2d_tanh3: "2D regression, 3 tanh",
  bnn_airfoil_tanh3: "Airfoil, 3 tanh",
  bnn_concrete_tanh3: "Concrete, 3 tanh",
  bnn_diabetes_tanh3: "Diabetes, 3 tanh",
  bnn_energy_tanh3: "Energy, 3 tanh",
  bnn_forest_fire_tanh3: "Forest fires, 3 tanh",
  bnn_yacht_tanh3: "Yacht, 3 tanh",
  bnn_sinusoidal_tanh16x3: "Sinusoid, 3 × 16 tanh",
  bnn_izmailov_tanh16x3: "Izmailov 1D, 3 × 16 tanh",
  bnn_regression2d_tanh16x3: "2D regression, 3 × 16 tanh",
  bnn_airfoil_tanh16x3: "Airfoil, 3 × 16 tanh",
  bnn_concrete_tanh16x3: "Concrete, 3 × 16 tanh",
  bnn_diabetes_tanh16x3: "Diabetes, 3 × 16 tanh",
  bnn_energy_tanh16x3: "Energy, 3 × 16 tanh",
  bnn_forest_fire_tanh16x3: "Forest fires, 3 × 16 tanh",
  bnn_yacht_tanh16x3: "Yacht, 3 × 16 tanh",
  bnn_concrete_relu50: "Concrete, 50 ReLU",
  bnn_energy_relu50: "Energy, 50 ReLU",
  bnn_yacht_relu50: "Yacht, 50 ReLU",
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
const { engineName, outcome, lower, measure, benchmarkRows, winners, cleanRuns, verdict, versionVerdict, sectionOf, versionMeasure, costs, comparable, costGap, runCostGap } = EvalResults;
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const label = (r) => (Object.hasOwn(names, r.target) ? names[r.target] : r.target);

// The report: one tab per subject, in reading order.
const tabs = {
  overview: { name: "Overview" },
  synthetic: { name: "Synthetic", about: "Known posteriors with hard geometry: separated modes, funnels and heavy tails." },
  posteriordb: { name: "PosteriorDB", about: "Published Stan models with reference draws." },
  applied: { name: "Applied & Textbook", about: "Statistical models written the way a textbook writes them." },
  bnn: { name: "BNN", about: "Small Bayesian neural networks." },
  gpu: { name: "GPU", about: "Large models on one GPU, Cascade against BlackJAX NUTS." },
  simulation: { name: "SBI & PFN" },
  versions: { name: "Versions" },
};
const cpuTabs = ["synthetic", "posteriordb", "applied", "bnn"];

// Each family has one switch. Options list [button label, full name] in
// button order; views fall back to the first recorded option when needed.
const families = {
  ess: {
    title: "Bias-ESS",
    options: {
      bias_ess_per_s: ["Per second", "Bias-ESS per second"],
      bias_ess_per_1k_evals: ["Per 1k evals", "Bias-ESS per 1,000 evaluations"],
      bias_ess: ["Per run", "Bias-ESS per run"],
      time_to_400_min_ess_warm_s: ["ESS, warm", "Warm time to 400 ESS"],
      time_to_400_min_ess_cold_s: ["ESS, cold", "Cold time to 400 ESS"],
      time_to_400_bias_ess_s: ["Bias-ESS", "Time to 400 Bias-ESS"],
      max_rss_mb: ["Peak memory", "Peak memory"],
    },
    // The bar shows one switch for each group, in this order.
    groups: [["", 3], ["Time to 400", 3], ["", 1]],
  },
  sbi: {
    title: "Score",
    options: {
      es_skill: ["Energy skill", "Energy skill (0 matches the prior, 1 is the most possible)"],
      energy_score: ["Energy score", "Energy score"],
      ref_c2st: ["C2ST", "Classifier accuracy against reference draws (0.5 means they look the same)"],
      heldout_log_q: ["Log q", "Log density at the true parameters"],
      total_wall_k1000_s: ["Time", "Seconds to train and then serve 1,000 observations"],
    },
  },
  pfn: {
    title: "Score",
    options: {
      energy_score: ["Energy score", "Energy score"],
      joint_nll: ["Joint NLL", "Joint negative log-likelihood per response"],
      marginal_crps: ["CRPS", "Marginal CRPS"],
      marginal_nll: ["Marginal NLL", "Marginal negative log-likelihood"],
      infer_ms: ["Time", "Milliseconds per task"],
    },
  },
};
const predictions = {
  accuracy: ["Accuracy", "Accuracy in %"],
  mean_nll: ["Mean NLL", "Mean negative log-likelihood"],
  brier: ["Brier", "Brier score"],
  ece: ["ECE", "Expected calibration error"],
  elpd: ["ELPD", "Expected log predictive density"],
  rmse: ["RMSE", "Root mean squared error"],
};
const paperScores = {
  lppd: ["LPPD", "Mean log predictive density"],
  rmse: ["RMSE", "Root mean squared error"],
  ece: ["ECE", "Expected calibration error"],
  tv: ["TV", "Total variation to the reference predictive"],
};
const tracks = { sbi: "Simulation-based", amortized: "Amortized", declared: "PFN, declared", blind: "PFN, blind" };
const NBSP = "\u00a0";
const CLEAN = "A run is clean with R̂ ≤ 1.05 and no divergences, or Pareto k̂ ≤ 0.5 for weighted samples. A clean run can still be inaccurate, which Bias-ESS measures. A dash means no diagnostic was recorded.";

const state = () => ({
  tab: "overview", ess: "bias_ess_per_s", sbi: "es_skill", pfn: "energy_score",
  prediction: "accuracy", paper: "lppd", lane: "cpu-4", study: null, open: null, pane: "diagnostics", run: null,
});
let s = state(),
  rows = [],
  manifest,
  publishedRev,
  current,
  sources = null, // model_sources.json once a model was opened, or the Error that stopped it
  version = 0;
const minus = (text) => text.replace("-", "−");
/* A cost with its unit: three digits, or none after the point on an axis. Never zero. */
function cost(v, k, round) {
  if (!(v > 0) || !Number.isFinite(v)) return "–";
  const digits = (x) => round ? +x.toPrecision(3) + "" : x >= 99.95 ? Math.round(x).toLocaleString("en-US") : x.toFixed(x >= 9.995 ? 1 : 2);
  const [x, unit] = k === "max_rss_mb" ? (v < 1023.5 ? [v, "MB"] : [v / 1024, "GB"])
    : v < 0.9995 ? [v * 1000, "ms"] : v < 59.95 ? [v, "s"] : v < 3597 ? [v / 60, "min"] : [v / 3600, "h"];
  return (x < 0.01 ? "<0.01" : digits(x)) + NBSP + unit;
}
function fmt(v, k, round) {
  if (costs.includes(k)) return cost(v, k, round);
  if (v === Infinity || v === -Infinity) return v < 0 ? "−∞" : "∞";
  if (!Number.isFinite(v)) return "–";
  if (["evals", "divs", "count"].includes(k)) return minus(Math.round(v).toLocaleString("en-US"));
  if (v === 0) return "0";
  const size = Math.abs(v);
  if (k === "risk") return minus(size < 1e-4 ? v.toExponential(1) : v.toPrecision(3));
  if (k === "accuracy") return (100 * v).toFixed(1);
  if (k === "max_rhat") return v.toFixed(3);
  if (size >= 100) return minus(Math.round(v).toLocaleString("en-US"));
  if (size >= 10) return minus(v.toFixed(1));
  const fine = ["energy_score", "es_skill", "ref_c2st", "coverage_90", "sbc_ks_stat", "marginal_crps", "decision_crps",
    "joint_nll", "marginal_nll", "excess_nll", "mean_nll", "brier", "ece", "elpd", "lppd", "rmse", "tv", "difference", "error"].includes(k);
  const digits = fine ? 3 : 2;
  return minus(size < 10 ** -digits ? v.toPrecision(2) : v.toFixed(digits));
}
const charts = EvalCharts({ esc, label, fmt });

const isInfinite = (m, k) => Boolean(m?.pfn && m[k + "_infinite"]);
const valueOf = (m, k) => (isInfinite(m, k) ? Infinity : outcome(m, k) === "ok" ? measure(m, k) : null);
const legacy = (m) => m && outcome(m) === "incomplete";
const ascending = (k) => lower.includes(k);
const better = (k) => (ascending(k) ? "lower" : "higher") + " is better";
const laneName = (lane) => ({ "cpu-1": "One thread", "cpu-4": "Four threads" })[lane] ?? EvalResults.laneName(lane, current.data);
const laneWords = (lane) => /^cpu-\d+$/.test(lane) ? laneName(lane).toLowerCase() : laneName(lane);
const reference = (id) => id === "prior_only_control" || id === "ExactBayesOracle";
const kernel = (text) => String(text ?? "").replaceAll("WalnutsNuts", "WALNUTS").replaceAll("RowMhmc", "ROW-MHMC")
  .replaceAll("×", " ×").replaceAll("+", " + ");

const versionData = () => (current.data.cascade_versions?.versions?.length ? current.data.cascade_versions : null);
const inTab = (tab) => tab === "versions" ? versionData()?.targets ?? []
  : rows.filter((r) => tab === "overview" ? r.suite < 2 : sectionOf(r) === tab);
const studyOf = (r) => [r.suite, r.track, r.lane].join("|");

/* Everything a tab needs to draw: its rows in the chosen scope, the measure and
 * the switches. The chosen lane or measure is kept in state even where a tab
 * lacks it, so it returns when the reader moves on. */
function view(tab = s.tab) {
  const all = inTab(tab);
  let scopes, scope;
  if (tab === "simulation") {
    const studies = new Map(all.map((r) => [studyOf(r), r]));
    const several = (r) => [...studies.values()].filter((x) => x.track === r.track).length > 1;
    scopes = [...studies].map(([id, r]) => ({ id, text: (tracks[r.track] ?? r.track) + (several(r) ? ", " + r.lane : ""), on: true }));
    scope = studies.has(s.study) ? s.study : scopes[0]?.id;
  } else {
    const has = new Set(all.map((r) => r.lane));
    const extra = [...has].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    const listed = tab === "gpu" ? extra : [...new Set(["cpu-4", "cpu-1", ...extra])];
    scopes = listed.map((id) => ({ id, text: laneName(id), on: has.has(id) }));
    scope = has.has(s.lane) ? s.lane : listed.find((id) => has.has(id));
  }
  const shown = all.filter((r) => (tab === "simulation" ? studyOf(r) : r.lane) === scope);
  const family = tab !== "simulation" ? "ess" : shown[0]?.suite === 4 ? "pfn" : "sbi";
  const options = families[family].options;
  // Versions compare ratios to nutpie, so a target needs nutpie > 0 and one measured version.
  // Above 1× must mean better there, which rules out the costs.
  const measured = (k) => shown.some((r) => tab === "versions"
    ? !costs.includes(k) && versionMeasure(r.nutpie, k) > 0 && Object.values(r.versions ?? {}).some((c) => versionMeasure(c, k) != null)
    : Object.values(r.methods).some((m) => valueOf(m, k) != null));
  const available = Object.keys(options).filter(measured);
  const key = available.includes(s[family]) ? s[family] : available[0] ?? Object.keys(options)[0];
  return { tab, rows: shown, scopes, scope, family, options, available, key, own: tab === "versions" ? [] : EvalResults.ownMethods(shown) };
}

const mark = (kind) => `<i class="mark ${kind}" aria-hidden="true"></i>`;
const samplers = (rs) => [...new Set(rs.flatMap((r) => Object.keys(r.methods)))];
const ownOf = (v, id) => v.own.find((o) => o.id === id);
const columnName = (v, id) => {
  const own = ownOf(v, id);
  if (!own) return esc(engineName(id));
  const page = { white: "passes", black: "cascade" }[own.mark];
  return mark(own.mark) + (page ? EvalSource.doc(page, esc(own.name)) : esc(own.name));
};
const fullName = (v, id) => {
  if (id === "native") return "<b>Cascade, native</b>";
  const own = ownOf(v, id);
  if (!own) return esc(engineName(id));
  const isCascade = /^(numenomics|cascade_v06)/.test(id);
  return `<b>${isCascade && own.name !== "Cascade" ? "Cascade, " + own.name.toLowerCase() : esc(own.name)}</b>`;
};
// Own methods first, then peers in the order the release lists them.
const ordered = (v) => {
  const own = v.own.map((o) => o.id);
  return [...own, ...samplers(v.rows).filter((id) => !own.includes(id))];
};

// An option that is off stays focusable, so that everyone can reach the reason, which shows on hover and focus.
const segment = (attr, name, items) => `<div class="seg" role="group" aria-label="${name}">${items.map((i) => {
  const why = `why-${attr}-${String(i.id).replace(/[^\w-]+/g, "-")}`;
  return `<button data-${attr}="${esc(i.id)}" aria-pressed="${i.pressed}"${i.on ? "" : ` aria-disabled="true" aria-describedby="${why}"`}>${esc(i.text)}</button>${i.on ? "" : `<span class="why" role="tooltip" id="${why}">${esc(i.why)}</span>`}`;
}).join("")}</div>`;
function controls(v) {
  const { title, groups = [["", Infinity]] } = families[v.family];
  const why = (id) => !costs.includes(id) ? "Not recorded here" : v.tab === "versions" ? "Not compared between versions"
    : "Not recorded here. Releases before v0.10.0 do not have it";
  const items = Object.entries(v.options).map(([id, [text]]) =>
    ({ id, text, pressed: id === v.key && v.available.includes(id), on: v.available.includes(id), why: why(id) }));
  return `<div class="controls"><span class="controls-title">${title}</span>
    ${groups.map(([name, n]) => `${name ? `<span class="controls-title">${name}</span>` : ""}${segment("measure", name || "Measure", items.splice(0, n))}`).join("")}
    ${segment("scope", v.tab === "simulation" ? "Study" : "Hardware", v.scopes.map((x) =>
      ({ ...x, pressed: x.id === v.scope, why: "Not run for this suite" })))}</div>`;
}
function navigation() {
  return `<nav class="tabs" aria-label="Evaluation report">${Object.entries(tabs).map(([id, { name }]) =>
    `<button data-tab="${id}" data-w="${esc(name)}" aria-pressed="${s.tab === id}"${inTab(id).length ? "" : " disabled"}>${esc(name)}</button>`).join("")}</nav>`;
}

/* ---------- shaded tables ---------- */
// Bias-ESS and speedups span orders of magnitude: log scale. Shares and coverage are bounded: tint() is linear.
const heatCell = (strength, extra = "") => `class="heat${extra}" style="--tint:${(6 + 94 * strength).toFixed(1)}%"`;
function heatKey(key) {
  const factors = Array.from({ length: EvalResults.HEAT_DECADES + 1 }, (_, d) => 10 ** d);
  const strengths = EvalResults.heat(factors.map((x) => 1 / x));
  return `<p class="heat-key">Times ${ascending(key) ? "above" : "below"} the best, log scale <span class="heat-ramp">${factors.map((x, i) =>
    `<span ${heatCell(strengths[i])}>${i ? x.toLocaleString("en-US") + "×" + (i === factors.length - 1 ? "+" : "") : "Best"}</span>`).join("")}</span></p>`;
}
const tint = (strength) => `style="--tint:${(100 * (0.03 + 0.42 * Math.max(0, Math.min(1, strength)))).toFixed(1)}%"`;
const divider = (v, i) => (i === v.own.length && i ? " divide" : "");
const tableHead = (v, first, ids) => `<thead><tr><th scope="col">${first}</th>${ids.map((id, i) =>
  `<th scope="col" class="${divider(v, i)}">${columnName(v, id)}</th>`).join("")}</tr></thead>`;
const absent = (v, i, text = "N/A", title = "") => `<td class="absent${divider(v, i)}"${title ? ` title="${title}"` : ""}>${text}</td>`;
const DAGGER = `<span class="dagger">†</span>`;
const DIVS_UNREPORTED = "Upstream <code>walnutpie</code> does not emit per-draw divergence flags; excluded from the divergence-free (<code>clean</code>) rate.";
const plain = (html) => html.replace(/<[^>]+>/g, "");
const plural = (n, one) => `${fmt(n, "count")} ${one}${n === 1 ? "" : "s"}`;
// Particle and variational methods follow no Hamiltonian trajectory that could diverge.
const noTrajectory = (id) => /smc|pathfinder/.test(id);
function describe(m, id = "") {
  const b = EvalResults.breakdown([m]);
  if (!b.runs) return "Diagnostics not recorded";
  const { k, n } = b.headline;
  return [
    b.clean.n && `${b.clean.k} of ${b.clean.n} runs clean`,
    b.completed.k < b.runs && `${b.completed.k} of ${b.runs} runs finished`,
    b.converged.n ? `${k} of ${n} runs converged${b.worstRhat == null ? "" : ` (worst R̂ ${b.worstRhat.toFixed(2)})`}` : b.clean.n ? "" : n ? `${k} of ${n} runs passed their diagnostics` : "R̂ not recorded",
    b.unreported ? "divergences not reported" : b.divergences != null ? plural(b.divergences, "divergence") : noTrajectory(id) ? "divergences do not apply" : "divergences not recorded",
  ].filter(Boolean).join(", ");
}

/* How many runs were clean, in words. A bare warning mark beside a score reads as "this sampler
 * failed", so every score carries its fraction, also when all runs were clean. */
const fraction = ({ k, n, word }) => `${k}/${n}${NBSP}<span class="unit">${word}</span>`;
const pill = (x) => `<span class="ratio ${x.kind}${x.kind === "unknown" && x.k < x.n ? " short" : ""}">${fraction(x)}${x.kind === "unknown" ? NBSP + DAGGER : ""}</span>`;
function ratio(m, id = "") {
  if (!m || m.sbi || m.pfn) return "";
  const x = verdict(m);
  return x ? `<span title="${describe(m, id)}">${pill(x)}</span>` : `<span class="ratio" title="Diagnostics not recorded">N/A</span>`;
}
// Explains only the kinds of fraction that this view shows, at its own number of runs.
const cleanKey = (v) => keyFor(v.rows.flatMap((r) => Object.values(r.methods)).filter((m) => outcome(m) !== "missing" && !m.sbi && !m.pfn).map(verdict));
// The Versions tab knows only the medians of a cell, so it cannot say what every run did.
const medianKey = {
  diverged: "No run was clean. All finished, with a median R̂ of at most 1.05 and a median of more than 0 divergences",
  none: "No run was clean. Some did not finish, or the medians do not show convergence with divergences",
};
function keyFor(seen, wording = {}) {
  const n = Math.max(1, ...seen.map((x) => x?.n ?? 0));
  const items = [
    ["clean", n, "clean", "Every run converged without a divergence"],
    ["some", n - 1, "clean", "Some runs were clean"],
    ["diverged", 0, "clean", "No run was clean, but all converged. Each had divergences"],
    ["none", 0, "clean", "No run was clean, and some did not converge or finish"],
    ["unfinished", 0, "finished", "No run finished"],
    ["unknown", n, "converged", "Clean is N/A, because this sampler does not report divergences"],
  ].filter(([kind]) => seen.some((x) => x?.kind === kind)).map(([kind, k, word, text]) => `<li>${pill({ kind, k, n, word })} ${wording[kind] ?? text}</li>`);
  if (!items.length) return "";
  if (seen.includes(null)) items.push(`<li><span class="ratio">N/A</span> No diagnostic was recorded</li>`);
  return `<div class="clean-key"><p><b>Clean runs.</b> The fraction with each score counts the runs that converged (R̂ ≤ 1.05) without a divergence. It is not a count of crashes: runs that were not clean are scored too.</p>
    <ul>${items.join("")}</ul></div>`;
}

function scoreCells(v, r, ids) {
  const values = ids.map((id) => valueOf(r.methods[id], v.key));
  const compared = ids.map((id) => comparable(r.methods[id], v.key));
  const strengths = EvalResults.heat(values.map((x, i) => (compared[i] ? x : null)), ascending(v.key));
  return ids.map((id, i) => {
    const m = r.methods[id];
    if (!m || outcome(m) === "missing") return absent(v, i, "N/A", "Not run on this model");
    if (values[i] == null && costs.includes(v.key)) return absent(v, i, `${noted("–", costGap(m, v.key))}<small>${ratio(m, id)}</small>`);
    if (!compared[i]) return `<td class="flat${divider(v, i)}">${noted(fmt(values[i], v.key), NOT_COMPARED)}<small>${ratio(m, id)}</small></td>`;
    if (values[i] == null) return verdict(m) ? absent(v, i, `–<small>${ratio(m, id)}</small>`)
      : absent(v, i, "–", legacy(m) ? "Incomplete (legacy)" : "Not recorded");
    return `<td ${heatCell(strengths[i], divider(v, i))}>${fmt(values[i], v.key)}<small>${ratio(m, id)}</small></td>`;
  }).join("");
}
function shareCell({ k, n }, extra = "") {
  if (!n) return `<td class="absent${extra}" title="Not recorded">–</td>`;
  return `<td class="${extra}" ${tint((k / n) ** 2)}>${fraction({ k, n, word: "clean" })}<small>${Math.round((100 * k) / n)}%</small></td>`;
}
// A value or a dash with its reason, for the pointer and for a screen reader.
const noted = (text, reason) => `<span role="img" title="${esc(reason)}" aria-label="${text === "–" ? "" : text + ". "}${esc(reason)}">${text}</span>`;
const NOT_COMPARED = "Some runs did not converge, so it is not compared";
const excluded = (m, key) => valueOf(m, key) != null && !comparable(m, key);
const scroller = (table) => `<div class="scroll" tabindex="0" role="group" aria-label="Table, scrolls sideways">${table}</div>`;
const section = (title, caption, body, aside = "") => `<section class="block"><div class="block-head"><h2>${title}</h2>${aside}</div>
  ${caption ? `<p class="lede">${caption}</p>` : ""}${body}</section>`;

function overview(v) {
  const ids = ordered(v);
  const groups = cpuTabs.map((tab) => ({ tab, all: inTab(tab), rs: v.rows.filter((r) => sectionOf(r) === tab) })).filter((g) => g.all.length);
  const scores = groups.map(({ tab, all, rs }) => `<tbody class="group"><tr><th colspan="${ids.length + 1}" scope="rowgroup">
      <button data-tab="${tab}">${esc(tabs[tab].name)} ›</button></th></tr>
    ${rs.map((r) => `<tr><th scope="row"><button data-tab="${tab}" data-model="${esc(r.target)}">${esc(label(r))}</button></th>${scoreCells(v, r, ids)}</tr>`).join("") ||
      `<tr><td class="absent only" colspan="${ids.length + 1}">Only run on ${esc([...new Set(all.map((r) => laneWords(r.lane)))].join(" and "))}</td></tr>`}</tbody>`).join("");
  return modeLegend(v) + section("Results",
    `${v.options[v.key][1]}, ${better(v.key)}. Stronger colour is closer to the best in the row.`,
    cleanKey(v) + costKey(v) + heatKey(v.key) + scroller(`<table class="shaded tight">${tableHead(v, "Model", ids)}${scores}</table>`)) +
  diagnostics(v);
}

/* What a cost includes. The three times differ in which phases they count and in which ESS they
 * reach, so each line draws its phases: filled when counted, dashed when left out. */
function costKey(v) {
  if (v.key === "max_rss_mb")
    return `<div class="cost-key"><p><b>Peak memory.</b> The most memory that a run held at once, as the median over runs. Faint marks and cells without colour are samplers that did not converge on that model. They are not compared, and lists put them last.</p></div>`;
  if (!costs.includes(v.key)) return "";
  const phases = (on) => `<span class="phases">${["Compile", "Warmup", "Sampling"].map((name, i) => `<i class="${on[i] ? "on" : ""}">${on[i] ? name : `<s>${name}</s>`}</i>`).join("")}</span>`;
  const lines = [
    ["time_to_400_min_ess_warm_s", "ESS, warm", [0, 1, 1], "The model is already compiled."],
    ["time_to_400_min_ess_cold_s", "ESS, cold", [1, 1, 1], "The first run, which has to compile."],
    ["time_to_400_bias_ess_s", "Bias-ESS", [0, 1, 1], "Warm, to a Bias-ESS of 400, which also counts the error against the reference."],
  ];
  return `<div class="cost-key"><p><b>Time to 400.</b> Wall time with the sampling phase scaled to reach an ESS of 400. ESS is the smaller of bulk and tail and comes from the chains alone, so a biased sampler can still look fast. A dash means that not every run converged (R̂ ≤ 1.05).</p>
    <dl>${lines.map(([id, name, on, text]) => `<div${id === v.key ? ' class="chosen"' : ""}><dt>${name}</dt><dd>${phases(on)}</dd><dd>${text}</dd></div>`).join("")}</dl></div>`;
}

/* ---------- what the words mean ---------- */
const { doc } = EvalSource;
function modeLegend(v) {
  if (!v.own.some((o) => ["white", "black"].includes(o.mark))) return "";
  const hasNative = v.rows.some((r) => r.native);
  const lines = [
    ["black", "Black-Box (BridgeStan)", `${doc("cascade", "Cascade")} samples the <code>.stan</code> program that CmdStan and nutpie run, through BridgeStan. No compiler rewrites.`],
    ["white", "White-Box (Stan → .num)", `${doc("importStan", "Imports")} the <code>.stan</code> file automatically, applies exact algebraic ${doc("passes", "compiler passes")}, then runs a compiled Rust/AVX2 density.`],
    hasNative && ["native", "Native (.num)", `Starts from a model written in ${doc("syntax", "<code>.num</code>")}, with the same passes and compiled Rust/AVX2 density. Listed when you select a model.`],
  ].filter(Boolean);
  return `<section class="modes" aria-label="What the modes mean"><dl>${lines.map(([kind, name, text]) =>
    `<div><dt>${mark(kind)}${name}</dt><dd>${text}</dd></div>`).join("")}</dl>
    <nav class="docs" aria-label="Explained in the docs">${["passes", "certificates", "cascade"].map((id) =>
      `<p>${doc(id)}<span>${esc(EvalSource.docs[id].text)}</span></p>`).join("")}</nav></section>`;
}

/* ---------- diagnostics ---------- */
const footnotes = (v) => {
  const cells = v.rows.flatMap((r) => Object.entries(r.methods));
  return [
    cells.some(([, m]) => m.divs_unreported) && `<p class="footnote">${DAGGER} ${DIVS_UNREPORTED}</p>`,
    cells.some(([id, m]) => noTrajectory(id) && EvalResults.runsOf(m).length) && `<p class="footnote"><span class="dagger">‡</span> This method follows no Hamiltonian trajectories, so divergences do not apply. Its clean rate uses its own diagnostic: R̂ between clouds, or Pareto k̂.</p>`,
  ].filter(Boolean).join("");
};
const notApplicable = (id, m) => m?.divs_unreported ? { sign: "†", title: plain(DIVS_UNREPORTED) }
  : noTrajectory(id) ? { sign: "‡", title: "This method follows no Hamiltonian trajectories, so divergences do not apply." } : null;
const missingDivs = (id, m) => {
  const why = notApplicable(id, m);
  return why ? `<span title="${why.title}">N/A${NBSP}<span class="dagger">${why.sign}</span></span>` : "–";
};

/* One line per sampler. Each column answers one question, so no single red fraction has to
 * stand for convergence, divergences and accuracy together. */
function samplerHealth(v) {
  const cell = ({ k, n }, title, word = "") => n ? `<td ${tint((k / n) ** 2)} title="${k} of ${n} runs ${title}">${word ? fraction({ k, n, word }) : `${k}/${n}`}<small>${Math.round(100 * k / n)}%</small></td>` : `<td class="absent" title="Not recorded">–</td>`;
  const body = ordered(v).map((id) => {
    const cells = v.rows.map((r) => r.methods[id]).filter(Boolean);
    const b = EvalResults.breakdown(cells);
    if (!b.runs) return "";
    const gap = !b.divergenceFree.n && missingDivs(id, cells.find((m) => m.divs_unreported) ?? cells[0]);
    const silent = b.silent;
    return `<tr><th scope="row">${fullName(v, id)}</th>${b.unreported ? `<td class="absent">${missingDivs(id, { divs_unreported: true })}</td>` : cell(b.clean, "are clean", "clean")}${cell(b.completed, "finished")}${cell(b.converged, "have R̂ ≤ 1.05")}${cell(b.strict, "have R̂ ≤ 1.01")}
      ${gap ? `<td class="absent">${gap}</td>` : cell(b.divergenceFree, "had no divergences")}${cell(b.accurate, "passed the Standard size of the referee")}
      <td class="flat silent">${silent ? `<b class="${silent.k ? "alert" : "good"}">${plural(silent.k, "silent failure")}</b><small>among ${plural(silent.n, "clean run")}</small>` : "–"}</td></tr>`;
  }).join("");
  const columns = ["Clean<small>converged, 0 divergences</small>", "Finished", "Converged<small>R̂ ≤ 1.05</small>", "Strict<small>R̂ ≤ 1.01</small>", "Divergence-free<small>0 divergences</small>", "Accurate<small>RefereeV2</small>", "Silent failures<small>clean but wrong</small>"];
  return body && scroller(`<table class="shaded health"><thead><tr><th scope="col">Sampler</th>${columns.map((t) => `<th scope="col">${t}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`);
}
/* One cell per model and sampler: its clean runs, then the reason why the others were not. */
function healthCell(v, r, id, i) {
  const m = r.methods[id];
  if (!m || outcome(m) === "missing") return absent(v, i, "N/A", "Not run on this model");
  const x = verdict(m);
  if (!x) return absent(v, i, "–", "Not recorded");
  const b = EvalResults.breakdown([m]), stopped = b.runs - b.completed.k;
  const reason = x.kind === "unknown" ? `<span class="${x.k < x.n ? "alert" : ""}">${fraction(x)}</span>`
    : x.kind === "clean" || x.kind === "unfinished" ? ""
    : stopped ? `${stopped} unfinished`
    : b.worstRhat > EvalResults.RHAT.clean ? `R̂ ${b.worstRhat.toFixed(2)}`
    : b.divergences ? plural(b.divergences, "divergence") : "";
  return `<td class="state ${x.kind}${divider(v, i)}" title="${describe(m, id)}">${x.kind === "unknown" ? `N/A${NBSP}${DAGGER}` : fraction(x)}${reason ? `<small>${reason}</small>` : ""}</td>`;
}
function modelHealth(v) {
  const ids = ordered(v);
  return `<h3>Clean runs, by model</h3>
    <p class="caption">The second line says why a run was not clean: the worst R̂, the number of divergences, or runs that did not finish.</p>` +
    scroller(`<table class="shaded tight">${tableHead(v, "Model", ids)}<tbody>${v.rows.map((r) =>
      `<tr><th scope="row">${esc(label(r))}</th>${ids.map((id, i) => healthCell(v, r, id, i)).join("")}</tr>`).join("")}</tbody></table>`);
}
function reactiveRetrySummary(v) {
  const withRetry = v.rows.filter((r) => r.retry?.methods && Object.keys(r.retry.methods).length);
  if (!withRetry.length) return "";
  const ids = [...new Set(withRetry.flatMap((r) => Object.keys(r.retry.methods)))];
  const cell = ({ k, n }, title, word = "") => n ? `<td ${tint((k / n) ** 2)} title="${k} of ${n} runs ${title}">${word ? fraction({ k, n, word }) : `${k}/${n}`}<small>${Math.round(100 * k / n)}%</small></td>` : `<td class="absent" title="Not recorded">–</td>`;
  const body = ids.map((id) => {
    const cells = withRetry.map((r) => r.retry.methods[id]).filter(Boolean);
    const b = EvalResults.breakdown(cells);
    if (!b.runs) return "";
    const silent = b.silent;
    return `<tr><th scope="row">${esc(engineName(id))}</th><td>${cells.length}</td>${cell(b.clean, "are clean", "clean")}${cell(b.completed, "finished")}${cell(b.converged, "have R̂ ≤ 1.05")}${cell(b.strict, "have R̂ ≤ 1.01")}${cell(b.divergenceFree, "had no divergences")}${cell(b.accurate, "passed the Standard size of the referee")}<td class="flat silent">${silent ? `<b class="${silent.k ? "alert" : "good"}">${plural(silent.k, "silent failure")}</b><small>among ${plural(silent.n, "clean run")}</small>` : "–"}</td></tr>`;
  }).join("");
  if (!body) return "";
  const columns = ["Models retried", "Clean<small>converged, 0 divergences</small>", "Finished", "Converged<small>R̂ ≤ 1.05</small>", "Strict<small>R̂ ≤ 1.01</small>", "Divergence-free<small>0 divergences</small>", "Accurate<small>RefereeV2</small>", "Silent failures<small>clean but wrong</small>"];
  return fold("reactive-retry", `Reactive practitioner retry companion (${plural(withRetry.length, "model")})`,
    `<p>Companion reactive practitioner retry runs executed only on default-failing or treedepth-saturated peers. Kept separate so primary default-method standings and denominators stay unchanged. Open a model row to inspect per-method retry metrics.</p>` +
    scroller(`<table class="shaded health"><thead><tr><th scope="col">Sampler</th>${columns.map((t) => `<th scope="col">${t}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`));
}
function diagnostics(v) {
  const terms = [
    ["Clean", "The run converged without a divergence. A run that is not clean can still be accurate. Finished counts crashes and timeouts."],
    ["Converged", "R̂ is at most 1.05, so the chains agree with each other. Strict uses 1.01."],
    ["Divergence-free", "No draw diverged. One divergence among 4,000 draws fails this column, but the run can still have converged."],
    ["Accurate", "The run matches the reference posterior at the Standard size of RefereeV2 or better, whatever its diagnostics say."],
    ["Silent failure", "A clean run whose answer is still wrong. Zero is best."],
  ];
  return section("Diagnostics", "Did the samplers work? Each column answers one question, counted over runs.",
    `<dl class="terms">${terms.map(([name, text]) => `<div><dt>${name}</dt><dd>${text}</dd></div>`).join("")}</dl>` +
    samplerHealth(v) + (v.tab === "overview" ? "" : modelHealth(v)) + footnotes(v) + reactiveRetrySummary(v) + walltimeSummary(v) + unwarned(v));
}

/* ---------- one line per model ---------- */
const size = (r) => !r.dim ? "" : r.suite === 4 ? r.dim + " queries" : r.dim + (r.suite === 3 ? " parameters" : " dimensions");
function number(m, k, note = "") {
  const runs = !m || verdict(m) ? ratio(m) : legacy(m) ? `<span class="alert">incomplete</span>`
    : m.gpu && m.max_rhat > 1.05 ? `<span class="alert">R̂ ${m.max_rhat.toFixed(2)}</span>` : ratio(m);
  const small = [note && esc(note), runs].filter(Boolean).join(" ");
  const exact = valueOf(m, k);
  const gap = m && costs.includes(k) ? costGap(m, k) ?? (excluded(m, k) ? NOT_COMPARED : null) : null;
  return `<span class="num"${gap ? "" : Number.isFinite(exact) ? ` title="${exact}${costs.includes(k) ? (k === "max_rss_mb" ? " MB" : " s") : ""}"` : ""}>${gap ? noted(fmt(exact, k), gap) : m ? fmt(exact, k) : "–"}${small ? `<small>${small}</small>` : ""}</span>`;
}
const peersOf = (v, r) => Object.fromEntries(Object.entries(r.methods).filter(([id]) => !ownOf(v, id)));
function bestPeer(v, r) {
  const id = [...winners({ ...r, methods: peersOf(v, r) }, v.key)][0];
  return id ? { id, m: r.methods[id] } : null;
}
const observed = (v) => v.rows.flatMap((r) => Object.entries(r.methods).filter(([id]) => !reference(id)).flatMap(([, m]) => {
  const ess = chainEss(m, v.key);
  return [valueOf(m, v.key), ess].filter(Number.isFinite);
}));
// The ordinary ESS in the unit of the switch. Null unless the run recorded it.
function chainEss(m, key) {
  const ess = m?.min_ess_bulk;
  if (!Number.isFinite(ess)) return null;
  if (key === "bias_ess") return ess;
  if (key === "bias_ess_per_s") return m.wall_s > 0 ? ess / m.wall_s : null;
  return key === "bias_ess_per_1k_evals" && m.evals > 0 ? (ess * 1000) / m.evals : null;
}
const lift = (v, i) => (v.own.length < 2 ? "" : i ? " low" : " high");

// A reading that is shown but not compared is drawn faint, with the reason in its tooltip.
const off = (m, key) => (excluded(m, key) ? " off" : "");
const offNote = (m, key) => (excluded(m, key) ? ". " + NOT_COMPARED : "");
function modelRow(v, r, scale) {
  const open = s.open === r.target;
  const best = bestPeer(v, r);
  const noReference = r.unavailable?.includes(v.key);
  const marks = [
    ...Object.entries(peersOf(v, r)).filter(([id]) => !reference(id)).map(([id, m]) =>
      ({ kind: "peer" + off(m, v.key), value: valueOf(m, v.key), title: engineName(id) + " " + fmt(valueOf(m, v.key), v.key) + offNote(m, v.key) })),
    ...v.own.map((o, i) => ({ kind: o.mark + lift(v, i) + off(r.methods[o.id], v.key), value: valueOf(r.methods[o.id], v.key), title: o.name + offNote(r.methods[o.id], v.key) })).reverse(),
  ];
  const cells = noReference ? `<span class="num none">No reference draws</span>`
    : v.own.map((o) => number(r.methods[o.id], v.key)).join("") +
      `<span class="num peer-cell">${best ? number(best.m, v.key, engineName(best.id)) : "–"}</span>`;
  return `<button class="row${open ? " open" : ""}" data-model="${esc(r.target)}" aria-expanded="${open}">
    <span class="name"><b>${esc(label(r))}</b><small>${esc([size(r), EvalSource.provenance(r)?.label].filter(Boolean).join(", "))}</small></span>
    ${charts.dots(scale, marks)}${cells}<span class="chevron" aria-hidden="true">›</span></button>${open ? detail(v, r, scale) : ""}`;
}
function legend(v) {
  const kinds = { white: "Cascade, white-box", black: "Cascade, black-box" };
  const peers = v.rows.some((r) => Object.keys(peersOf(v, r)).some((id) => !reference(id)));
  return `<div class="legend">${v.own.map((o) => `<span>${mark(o.mark)}${esc(kinds[o.mark] ?? o.name)}</span>`).join("")}
    ${peers ? `<span>${mark("peer")}Other ${v.family === "ess" ? "samplers" : "methods"}</span>` : ""}</div>`;
}

function results(v) {
  const scale = charts.scale(v.key, observed(v));
  const first = v.rows[0];
  const about = v.tab === "simulation" ? {
    sbi: "Every method learns from the same frozen simulations, without the likelihood.",
    amortized: "One trained method serves many observations. A + marks methods refined with the joint density.",
    declared: "Joint predictions for a block of queries, with the model family declared.",
    blind: "Joint predictions from raw tables, without any hint about their structure.",
  }[first.track] ?? "" : tabs[v.tab].about;
  const mix = EvalSource.composition(v.rows);
  const head = `<div class="row row-head"><span>Model</span>${charts.axis(scale)}
    ${v.own.map((o) => `<span class="num">${esc(o.name)}</span>`).join("")}<span class="num peer-cell">Best other</span><span></span></div>`;
  return section("Results",
    `${about}${mix ? ` This table has ${mix}.` : ""} ${v.options[v.key][1]}, ${better(v.key)}. Select a model to see every ${v.family === "ess" ? "sampler" : "method"}.`,
    `${v.family === "ess" ? cleanKey(v) + costKey(v) : ""}${legend(v)}<div class="rows own-${v.own.length}">${head}${v.rows.map((r) => modelRow(v, r, scale)).join("")}</div>`);
}

/* ---------- one model, every method ---------- */
const seconds = (x) => (Number.isFinite(x) ? (x > 0 && x < 0.01 ? "<0.01" : fmt(x, "time")) + " s" : "–");
const basis = (m) => m?.status === "skipped" ? (m.skip_reason === "grade_a_only" ? "Analytic only" : "Continuous only")
  : { trained_under_meter: "Fitted here", inference_with_supplied_artifact: "Pretrained" }[m?.provenance] ?? "Analytic";
function detailColumns(v, hasEss) {
  const score = { title: costs.includes(v.key) ? (v.key === "max_rss_mb" ? "Memory" : "To 400") : v.family === "ess" ? "Bias-ESS" : v.options[v.key][0], text: (m) => {
    const text = fmt(valueOf(m, v.key), v.key), reason = costs.includes(v.key) && (costGap(m, v.key) ?? (excluded(m, v.key) ? NOT_COMPARED : null));
    return reason ? noted(text, reason) : text;
  } };
  if (v.family === "ess") return [score,
    hasEss ? { title: "ESS", quiet: true, text: (m) => fmt(chainEss(m, v.key), v.key) } : { title: "Wall time", quiet: true, text: (m) => seconds(m.wall_s) },
    { title: "Clean runs", always: true, text: (m) => verdict(m) ? ratio(m) : "–" }];
  return [score, { title: "90% coverage", quiet: true, text: (m) => fmt(valueOf(m, "coverage_90"), "coverage_90") },
    v.family === "pfn" ? { title: "Basis", text: basis } : { title: "Training", text: (m) => seconds(valueOf(m, "train_s")) }];
}
function ranked(v, r) {
  const rank = (m) => { const x = valueOf(m, v.key); return x == null ? Infinity : ascending(v.key) ? x : -x; };
  return ordered({ ...v, rows: [r] }).filter((id) => r.methods[id]).map((id) => [id, r.methods[id]])
    .sort((a, b) => { const last = excluded(a[1], v.key) - excluded(b[1], v.key);
      if (last && rank(a[1]) !== Infinity && rank(b[1]) !== Infinity) return last;
      const x = rank(a[1]), y = rank(b[1]); return x === y ? 0 : x - y; });
}
function fieldTable(v, entries, fields) {
  const used = fields.filter(([k]) => entries.some(([, m]) => (m[k] ?? "") !== "" || isInfinite(m, k)));
  if (!used.length) return "";
  return scroller(`<table class="plain"><thead><tr><th scope="col">${v.family === "ess" ? "Sampler" : "Method"}</th>${used.map(([, title]) => `<th scope="col">${title}</th>`).join("")}</tr></thead>
    <tbody>${entries.map(([id, m]) => `<tr><th scope="row">${fullName(v, id)}</th>${used.map(([k, , show]) => {
      const x = isInfinite(m, k) ? Infinity : m[k];
      return `<td>${x == null ? "–" : typeof show === "function" ? show(x) : esc(fmt(x, show ?? k))}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table>`);
}
const fold = (id, title, body) => (body ? `<details data-fold="${id}"><summary>${title}</summary>${body}</details>` : "");
const costFields = [
  ["jit_s", "JIT", seconds], ["warmup_s", "Warmup", seconds], ["sample_s", "Sampling", seconds],
  ["evals", "Evaluations"], ["warmup_evals", "Warmup evals", "evals"], ["sampling_evals", "Sampling evals", "evals"],
  ["ess_bulk_per_1k_evals", "Bulk ESS per 1k evals"], ["evals_per_draw", "Evals per draw"],
];
const accuracyFields = [
  ["median_n_rel", "Matches i.i.d. at", (n) => (n ? fmt(n, "count") : "none")],
  ["debiased_bias_ess", "Debiased Bias-ESS"], ["mean_std_risk", "Mean risk", "risk"], ["worst_bias_share", "Bias share", "error"],
  ["worst_group", "Weakest on", esc], ["routing_kernel", "Kernel", (k) => esc(kernel(k))],
];
const sbiFields = [
  ["energy_score", "Energy score"], ["es_skill", "Energy skill"], ["worst_es", "Worst stratum", "energy_score"], ["heldout_log_q", "Log q"], ["ref_c2st", "C2ST"],
  ["ref_sw1", "Sliced W₁", "error"], ["coverage_90", "90% coverage"], ["sbc_ks_stat", "SBC KS"], ["train_s", "Training", seconds],
  ["infer_ms", "Per observation", (x) => fmt(x) + " ms"], ["total_wall_k1000_s", "1,000 observations", seconds], ["backend", "Backend", esc], ["hardware_used", "Ran on", esc],
];
const pfnFields = [
  ["energy_score", "Energy score"], ["joint_nll", "Joint NLL"], ["marginal_crps", "CRPS"], ["marginal_nll", "Marginal NLL"], ["decision_crps", "Decision CRPS"],
  ["excess_nll", "Excess NLL"], ["coverage_90", "90% coverage"], ["infer_ms", "Per task", (x) => fmt(x) + " ms"], ["train_s", "Training", seconds],
];
function facts(r) {
  if (r.suite === 4) return [r.n_context && r.n_context + " context rows", r.feature_dim && r.feature_dim + " features", r.dim && r.dim + " queries",
    r.k && r.k + " paired tasks", r.grade === "A" && "analytic answer available"];
  if (r.suite === 3) return [r.obs_dim && r.obs_dim + " observed values", { exchangeable_set: "exchangeable set", sequence_1d: "time series" }[r.obs_kind],
    r.bounded && "bounded parameters"];
  return [];
}
/* Every method on one line: its score, and for samplers the ESS its own chains claim. */
function methodLines(v, r, entries, scale) {
  const hasEss = v.family === "ess" && [...v.rows, r].some((x) => Object.values(x.methods).some((m) => chainEss(m, v.key) != null));
  const columns = detailColumns(v, hasEss);
  const head = `<div class="row sub row-head"><span>${v.family === "ess" ? "Sampler" : "Method"}${hasEss ? ", wall time" : ""}</span>
    <span class="plot-cell">${hasEss ? `<span class="inline-key">${mark("ring")}ESS from the chains</span>` : ""}</span>
    ${columns.map((c) => `<span class="num">${c.title}</span>`).join("")}<span></span></div>`;
  const lines = entries.map(([id, m]) => {
    const own = id === "native" ? { mark: "native" } : ownOf(v, id), done = !legacy(m) && outcome(m) !== "missing";
    const note = legacy(m) ? "Incomplete (legacy)" : reference(id) ? "reference" : hasEss ? seconds(m.wall_s) : "";
    return `<div class="row sub"><span class="name">${fullName(v, id)}${note ? ` <small class="aside">${note}</small>` : ""}</span>
      ${charts.dots(scale, [{ kind: (own?.mark ?? "peer") + " solo" + off(m, v.key), title: excluded(m, v.key) ? NOT_COMPARED : "", value: valueOf(m, v.key), alt: hasEss ? chainEss(m, v.key) : null }])}
      ${columns.map((c) => `<span class="num${c.quiet ? " quiet" : ""}">${done || c.always || c === columns[0] || c.title === "Basis" ? c.text(m) : "–"}</span>`).join("")}<span></span></div>`;
  }).join("");
  const essNote = !hasEss ? "" : " The circle is the usual ESS, calculated from the chains alone." + (v.tab === "gpu"
    ? " It counts every kept draw, while Bias-ESS stops at 1,024 draws." : " A circle well to the right means the chains look better than the answer is.");
  return `${head}${lines}${costs.includes(v.key) ? `<p class="caption">${v.options[v.key][1]}, ${better(v.key)}.</p>` : v.family === "ess" ? `<p class="caption">Bias-ESS measures accuracy against the reference.${essNote}</p>` : ""}`;
}
function detail(v, r, scale) {
  if (v.family === "ess") return drawer(v, r, scale);
  const entries = ranked(v, r);
  const complete = entries.filter(([, m]) => outcome(m) === "ok");
  const about = facts(r).filter(Boolean).join(", ");
  return `<div class="detail">${methodLines(v, r, entries, scale)}
    ${fold("all", "All measures", fieldTable(v, complete, v.family === "sbi" ? sbiFields : pfnFields))}
    ${about ? `<p class="caption">${esc(about[0].toUpperCase() + about.slice(1))}.</p>` : ""}</div>`;
}

/* ---------- one model: diagnostics and source ---------- */
const compiled = (r) => Object.entries(r.methods).some(([id, m]) => ["white", "native"].includes(EvalSource.mode(id, m)?.kind));
const panes = { diagnostics: "Detailed diagnostics", source: "Model source" };
function drawer(v, r, scale) {
  // The .num model is one more contender here. It has no column in the tables above.
  const row = r.native ? { ...r, methods: { ...r.methods, native: r.native } } : r;
  const from = EvalSource.provenance(r);
  const pane = Object.hasOwn(panes, s.pane) ? s.pane : "diagnostics";
  return `<div class="detail drawer"><div class="drawer-head">
      ${from ? `<p><span class="tag ${from.id}">${esc(from.label)}</span> ${esc(from.text)}</p>` : ""}<p class="quiet">${budgetNote(row)}</p>
      ${compiled(row) ? `<p>In the docs: what the ${doc("passes", "compiler passes")} rewrite, what ${doc("certificates", "Lean 4 certifies")}, and what ${doc("cascade", "Cascade")} adapts at run time.</p>` : ""}</div>
    <div class="panes" role="group" aria-label="Details of ${esc(label(r))}">${Object.entries(panes).map(([id, name]) =>
      `<button data-pane="${id}" data-w="${name}" aria-pressed="${id === pane}">${name}</button>`).join("")}</div>
    ${pane === "source" ? `<div data-slot="source">${EvalSource.panel(r, sources)}</div>` : diagnosticsPane(v, row, scale)}</div>`;
}
function budgetNote(r) {
  const b = current.data.provenance?.budget?.[r.lane];
  const runs = Math.max(0, ...Object.values(r.methods).map((m) => EvalResults.runsOf(m).length));
  const count = (n) => n.toLocaleString("en-US");
  const schedule = b?.n_chains > 0 && b.n_draws > 0
    && `${b.n_chains} chains × (${b.warmup > 0 ? count(+b.warmup) + " warmup + " : ""}${count(b.n_draws / b.n_chains)} draws)`;
  return [
    runs && `${plural(runs, "run")} per sampler${schedule ? `, each ${schedule}` : ""}.`,
    schedule && r.methods.blackjax_smc && `BlackJAX SMC keeps ${count(b.n_draws)} particles instead.`,
    b?.package_defaults && "Other settings are the defaults of each package.",
  ].filter(Boolean).join(" ");
}
const TIERS = {
  Precision: ["good", "Matches as many independent draws as the run kept"],
  Standard: ["good", "Matches a quarter as many independent draws as the run kept"],
  Suspect: ["caution", "Matches only a sixteenth or fewer"],
  Failed: ["alert", "Fails even the smallest size"],
  "Not scored": ["quiet", "No referee result was recorded"],
};
const tier = (name, count) => `<span class="${TIERS[name][0]}" title="${TIERS[name][1]}">${count > 1 ? count + NBSP : ""}${name}</span>`;
function tiersOf(m) {
  const runs = EvalResults.runsOf(m).filter((run) => run.rung != null).map((run) => run.tier);
  const legacyRungs = typeof m.rungs === "string" ? m.rungs.split("+").map((x) => x.split("×")) : Object.entries(m.rungs ?? {});
  const names = runs.length ? runs : legacyRungs.flatMap(([rung, n]) => Array(+n || 0).fill(EvalResults.tierOf(rung)));
  const counts = Object.keys(TIERS).map((name) => [name, names.filter((x) => x === name).length]).filter(([, n]) => n);
  return counts.length ? counts.map(([name, n]) => tier(name, n)).join("<br>") : tier("Not scored", 1);
}
const lowest = (m, key) => { const xs = EvalResults.runsOf(m).map((run) => run[key]).filter((x) => x != null); return xs.length ? Math.min(...xs) : null; };
const rateOf = (m, kind) => m.wall_s > 0 && m[`min_ess_${kind}`] != null ? m[`min_ess_${kind}`] / m.wall_s : m[`ess_${kind}_per_s`];
const rhatText = (x) => x == null ? "–" : `<span class="${x > EvalResults.RHAT.clean ? "alert" : ""}">${x.toFixed(x < 2 ? 3 : 2)}</span>`;
const costCell = (key) => (m) => {
  const gap = costGap(m, key);
  return gap ? noted("–", gap) : excluded(m, key) ? noted(fmt(measure(m, key), key), NOT_COMPARED) : fmt(measure(m, key), key);
};
const metricGroups = [
  ["Chains alone (ArviZ)", [
    ["max R̂", "Split rank-normalized R̂ (Vehtari et al. 2021), worst parameter of the worst run", (m) => rhatText(EvalResults.breakdown([m]).worstRhat ?? m.max_rhat)],
    ["Bulk-ESS", "Smallest bulk effective sample size over all parameters", (m) => fmt(m.min_ess_bulk, "count")],
    ["Tail-ESS", "Smallest tail effective sample size over all parameters", (m) => fmt(m.min_ess_tail, "count")],
    ["Bulk-ESS/s", "Bulk-ESS divided by wall time", (m) => fmt(rateOf(m, "bulk"))],
    ["Tail-ESS/s", "Tail-ESS divided by wall time", (m) => fmt(rateOf(m, "tail"))]]],
  ["Against the reference", [
    ["Bias-ESS/s", "Bias-ESS divided by wall time", (m) => fmt(m.bias_ess_per_s)],
    ["RefereeV2", "Runs in each accuracy tier", tiersOf]]],
  ["Sampler health", [
    ["Divergences", "Divergent draws over all runs", (m, id) => {
      const x = EvalResults.breakdown([m]).divergences ?? (m.divs_unreported ? null : m.divs);
      return x == null ? missingDivs(id, m) : `<span class="${x ? "caution" : ""}">${fmt(x, "divs")}</span>`;
    }],
    ["E-BFMI", "Smallest energy Bayesian fraction of missing information over all runs", (m) => fmt(lowest(m, "ebfmi") ?? m.min_ebfmi ?? m.ebfmi).replace("–", "N/A")]]],
  ["Time", [
    ["Wall", "Warmup and sampling", (m) => seconds(m.wall_s) + (m.wall_includes_compile ? `${NBSP}*` : "")],
    ["Compile", "Building the model", (m) => seconds(m.compile_s)],
    ["Total", "Compile and wall time together", (m) => seconds(m.total_s ?? (m.compile_s != null && m.wall_s != null ? m.compile_s + m.wall_s : null))]]],
  ["Time to 400", [
    ["ESS, warm", "Warmup, and sampling scaled to 400 ESS (the smaller of bulk and tail)", costCell("time_to_400_min_ess_warm_s")],
    ["ESS, cold", "Compile, warmup, and sampling scaled to 400 ESS", costCell("time_to_400_min_ess_cold_s")],
    ["Bias-ESS", "Warmup, and sampling scaled to a Bias-ESS of 400", costCell("time_to_400_bias_ess_s")]]],
  ["Memory", [
    ["Peak", "The most memory that a run held at once (resident set size)", costCell("max_rss_mb")]]],
];
function metricTable(v, entries) {
  const cells = metricGroups.map(([, columns]) => columns);
  const edge = (i) => (i ? "" : ' class="edge-left"');
  return scroller(`<table class="plain metrics"><thead><tr><td></td>${metricGroups.map(([name, columns]) => `<th scope="colgroup" colspan="${columns.length}" class="edge-left">${name}</th>`).join("")}</tr>
    <tr><th scope="col">Sampler</th>${cells.map((columns) => columns.map(([name, title], i) => `<th scope="col"${edge(i)} title="${title}">${name}</th>`).join("")).join("")}</tr></thead>
    <tbody>${entries.map(([id, m]) => {
      const mode = EvalSource.mode(id, m), done = outcome(m) !== "missing";
      return `<tr><th scope="row">${fullName(v, id)}${mode ? `<small title="${esc(mode.text)}">${mark(mode.kind)}${mode.kind === "black" ? mode.name : doc("passes", mode.name, mode.text)}</small>` : ""}</th>
        ${cells.map((columns) => columns.map(([, , show], i) => `<td${edge(i)}>${done ? show(m, id) : "–"}</td>`).join("")).join("")}</tr>`;
    }).join("")}</tbody></table>`);
}
const FLAGS = { clean: ["good", "clean"], flagged: ["caution", "not clean"], silent_fail: ["alert", "silent failure"] };
const REFEREE_TESTS = [
  ["T1_location", "T1 Location", "whitened means"], ["T2_copula", "T2 Dependence", "rank copula"], ["T3_sliced_w1", "T3 Shape", "sliced W₁ over marginals and projections"],
  ["T4_mmd2", "T4 Joint", "asinh-MMD² of the joint distribution"], ["T5_domain", "T5 Modes and tails", "mode or tail mass"],
];
// Whether this release records a cost at all. If so, every sampler gets the column.
const records = (key) => rows.some((r) => Object.values(r.methods).some((m) => m[key] !== undefined || m.seeds?.[key] !== undefined));
/* Every run of one sampler, with a switch between samplers. */
function runPane(v, entries) {
  const listed = entries.filter(([, m]) => EvalResults.runsOf(m).length);
  if (!listed.length) return "";
  const chosen = [s.run, ...v.own.map((o) => o.id)].find((x) => listed.some(([id]) => id === x));
  const [id, m] = listed.find(([x]) => x === chosen) ?? listed[0];
  const runs = EvalResults.runsOf(m);
  const optional = (key, title, show) => runs.some((run) => run[key] != null) && [title, (run) => show(run[key])];
  const columns = [
    ["Wall", (run) => seconds(run.wall)], ["max R̂", (run) => rhatText(run.rhat)],
    ["min Bulk-ESS", (run) => fmt(run.bulk, "count")], ["min Tail-ESS", (run) => fmt(run.tail, "count")],
    ["Divergences", (run) => run.divs == null ? missingDivs(id, m) : `<span class="${run.divs ? "caution" : ""}">${fmt(run.divs, "divs")}</span>`],
    optional("ebfmi", "E-BFMI", (x) => fmt(x)), optional("pareto", "Pareto k̂", (x) => fmt(x)), optional("kish", "Kish ESS", (x) => fmt(x, "count")),
    ...Object.entries({ time_to_400_min_ess_warm_s: "To 400 ESS, warm", time_to_400_min_ess_cold_s: "To 400 ESS, cold", max_rss_mb: "Peak memory" })
      .filter(([key]) => records(key)).map(([key, title]) => [title, (run) => { const gap = runCostGap(run, key); return gap ? noted("–", gap) : fmt(run[key], key); }]),
    ["Bias-ESS", (run) => fmt(run.bias, "bias_ess")],
    ["RefereeV2", (run) => `${tier(run.tier, 1)}${run.n ? `<small>${fmt(run.n, "count")} i.i.d. draws</small>` : ""}`],
    ["Diagnostics", (run) => !run.ok ? `<span class="alert">${esc(run.status)}</span>` : FLAGS[run.flag] ? `<span class="${FLAGS[run.flag][0]}">${FLAGS[run.flag][1]}</span>` : m.divs_unreported ? missingDivs(id, m) : "–"],
  ].filter(Boolean);
  const table = (columns) => scroller(`<table class="plain"><thead><tr><th scope="col">Seed</th>${columns.map(([t, , title]) => `<th scope="col"${title ? ` title="${title}"` : ""}>${t}</th>`).join("")}</tr></thead>
    <tbody>${runs.map((run) => `<tr><th scope="row">${esc(run.seed)}</th>${columns.map(([, show]) => `<td>${show(run)}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
  const tests = runs.some((run) => run.referee?.stats)
    ? `<h3>The five referee tests</h3><p class="caption">Each value is a distance from the reference, so smaller is better.</p>` +
      table(REFEREE_TESTS.map(([key, name, title]) => [name, (run) => fmt(run.referee?.stats?.[key], "error"), title]))
    : `<p class="caption">A tier needs all five RefereeV2 tests: ${REFEREE_TESTS.map(([, name, title]) => `${name} (${title})`).join(", ")}. This release records the tier, not the five values.</p>`;
  const nameOf = (x) => x === "native" ? "Native" : ownOf(v, x)?.name ?? engineName(x);
  return `<h3>Every run</h3>${segment("run", "Sampler", listed.map(([x]) => ({ id: x, text: nameOf(x), pressed: x === id, on: true })))}
    ${table(columns)}${tests}`;
}
function retryCompanionBlock(v, r) {
  const methods = r.retry?.methods;
  if (!methods || !Object.keys(methods).length) return "";
  const rank = (m) => { const x = valueOf(m, v.key); return x == null ? Infinity : ascending(v.key) ? x : -x; };
  const retryEntries = Object.entries(methods).sort((a, b) => {
    const x = rank(a[1]), y = rank(b[1]);
    return x === y ? a[0].localeCompare(b[0]) : x - y;
  });
  return `<h3>Reactive practitioner retry (companion)</h3>
    <p class="caption">Self-diagnostic retry ladder run only on default-failing or treedepth-saturated peers for this model. Excluded from primary default-method rankings and denominators.</p>
    ${metricTable(v, retryEntries)}`;
}
function diagnosticsPane(v, r, scale) {
  const entries = ranked(v, r);
  const complete = entries.filter(([, m]) => outcome(m) === "ok");
  const native = r.methods.native?.wall_includes_compile ? " * The native wall time already includes compiling." : "";
  return `${metricTable(v, entries)}
    <p class="caption">R̂ shows the worst run and divergences are summed. All other numbers are the median run.${native}</p>${footnotes({ ...v, rows: [r] })}
    <h3>${costs.includes(v.key) ? v.options[v.key][1] : "Accuracy beside chain ESS"}</h3>${methodLines(v, r, entries, scale)}
    ${runPane(v, entries)}
    ${retryCompanionBlock(v, r)}
    ${fold("cost", "More on cost and error estimates", fieldTable(v, complete, costFields) + fieldTable(v, complete, accuracyFields))}
    ${fold("risk", "Paired differences in risk, Cascade minus the other sampler", charts.riskForest(r))}
    ${runCard(r)}`;
}
/* Where and how these runs were made. A line appears once the release records it. */
function runCard(r) {
  const { thermal_audit: thermal } = current.data.provenance ?? {};
  const audit = r.thermal_audit ?? thermal?.[r.source] ?? (thermal && "passed" in thermal ? thermal : null) ?? current.data.thermal_audit;
  const lines = [...machineFacts(current.data), ["Heat and clock", audit && thermalText(audit)]].filter(([, text]) => text);
  return `<h3>How these runs were made</h3><dl class="facts">${lines.map(([name, text]) => `<div><dt>${name}</dt><dd>${text}</dd></div>`).join("")}
    <div data-slot="parity"${EvalSource.parity(r, sources) ? "" : " hidden"}><dt>Parity</dt><dd>${EvalSource.parity(r, sources)}</dd></div>
    ${compiled(r) ? `<div><dt>Proofs</dt><dd>Each exact rewrite of the compiler carries a certificate. ${doc("certificates")} says what is proven. Convergence is measured here, not proven.</dd></div>` : ""}</dl>`;
}
function thermalText(a) {
  const verdict = a.skipped_no_sensors ? "No sensors were available" : a.passed ? `<span class="good">Passed</span>` : `<span class="alert">Did not pass</span>`;
  const parts = [
    a.max_freq_spread_pct != null && `clock speed differed by ${fmt(a.max_freq_spread_pct)}% between samplers`,
    a.max_temp_spread_c != null && `temperature by ${fmt(a.max_temp_spread_c)} °C`,
    a.throttle_events != null && plural(a.throttle_events, "throttle event"),
  ].filter(Boolean).join(", ");
  const methods = Object.entries(a.per_method ?? {}).map(([id, m]) => [EvalResults.engineName(id.split(":")[0]), m]);
  const cell = (x, unit) => x == null ? "–" : fmt(x) + NBSP + unit;
  return `${[verdict, parts].filter(Boolean).join(": ")}.${a.reason && !a.passed ? ` ${esc(a.reason)}` : ""}${methods.length ? fold("thermal", "By sampler", scroller(`<table class="plain"><thead><tr>${["Sampler", "Median clock", "Start temperature", "Mean temperature", "Power"].map((t) => `<th scope="col">${t}</th>`).join("")}</tr></thead>
    <tbody>${methods.map(([name, m]) => `<tr><th scope="row">${esc(name)}</th><td>${cell(m.median_freq_mhz, "MHz")}</td><td>${cell(m.median_pkg_temp_c_start, "°C")}</td><td>${cell(m.median_pkg_temp_c_mean, "°C")}</td><td>${cell(m.median_ppt_w, "W")}</td></tr>`).join("")}</tbody></table>`)) : ""}`;
}

/* ---------- sections that belong to one tab ---------- */
function heldOut(v) {
  const rs = v.rows.filter((r) => Object.values(r.methods).some((m) => m.predictive));
  if (!rs.length) return "";
  const k = s.prediction, ids = ordered(v);
  const switcher = segment("prediction", "Prediction measure", Object.entries(predictions).map(([id, [text]]) => ({ id, text, pressed: id === k, on: true })));
  const body = rs.map((r) => {
    const best = winners(r, k);
    return `<tr><th scope="row">${esc(label(r))}</th>${ids.map((id, i) => {
      const x = valueOf(r.methods[id], k);
      return x == null ? absent(v, i, r.methods[id] ? "–" : "N/A")
        : `<td class="flat${best.has(id) ? " best" : ""}${divider(v, i)}"${legacy(r.methods[id]) ? ' title="Incomplete (legacy)"' : ""}>${fmt(x, k)}</td>`;
    }).join("")}</tr>`;
  }).join("");
  return section("Predictions", `${predictions[k][1]} on held-out data, ${better(k)}. Best in bold.`,
    scroller(`<table class="shaded tight">${tableHead(v, "Dataset", ids)}<tbody>${body}</tbody></table>`), switcher);
}
/* The networks of two papers, by their scores and against their samplers. */
function paperBenchmarks() {
  const block = current.data.friends?.bnn_protocol;
  if (s.tab !== "bnn" || !block?.rows?.length) return "";
  const k = s.paper, methods = new Map(), targets = new Map();
  for (const r of block.rows) {
    const id = r.method + (r.size ? ":" + r.size : "");
    const contract = { whitebox: ", white-box", blackbox: ", black-box" }[r.access_contract] ?? "";
    methods.set(id, engineName(r.method).replace(/ \(.*\)$/, "") + contract + (r.size ? `, size ${r.size}` : ""));
    if (!targets.has(r.target)) targets.set(r.target, new Map());
    targets.get(r.target).set(id, r);
  }
  const sign = ascending(k) ? -1 : 1;
  const body = [...targets].map(([target, cells]) => {
    const best = Math.max(...[...cells.values()].map((r) => (r[k] == null ? -Infinity : sign * r[k])));
    return `<tr><th scope="row">${esc(label({ target }))}</th>${[...methods.keys()].map((id) => {
      const r = cells.get(id);
      if (!r) return `<td class="absent" title="Not run on this model">N/A</td>`;
      if (r[k] == null) return `<td class="absent" title="${esc([...new Set(r.status)].join(", "))}">–</td>`;
      return `<td class="flat${sign * r[k] === best ? " best" : ""}" title="${esc(`${fmt(r.wall_s)} s, ${fmt(r.evals, "evals")} evaluations`)}">${fmt(r[k], k)}</td>`;
    }).join("")}</tr>`;
  }).join("");
  const switcher = segment("paper", "Score", Object.entries(paperScores).map(([id, [text]]) => ({ id, text, pressed: id === k, on: true })));
  return section("Benchmarks from the papers", `${paperScores[k][1]} on held-out data, ${better(k)}. The regression networks of Wiese et al. (2023) and Izmailov et al. (2021), with splits of our own, against the samplers of both papers at their settings. A good prediction does not prove a good posterior: a dash under TV means no certified reference exists.`,
    scroller(`<table class="shaded tight"><thead><tr><th scope="col">Dataset</th>${[...methods.values()].map((t) => `<th scope="col">${esc(t)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`), switcher);
}
function gpuTables(v) {
  const table = (fields) => scroller(`<table class="plain grouped"><thead><tr><th scope="col">Model</th><th scope="col">Sampler</th>${fields.map(([, t]) => `<th scope="col">${t}</th>`).join("")}</tr></thead>
    ${v.rows.map((r) => { const ids = ordered({ ...v, rows: [r] }); return `<tbody>${ids.map((id, i) => {
      const m = r.methods[id];
      return `<tr>${i ? "" : `<th scope="rowgroup" rowspan="${ids.length}">${esc(label(r))}</th>`}<th scope="row">${fullName(v, id)}</th>${fields.map(([k, , show]) => {
        const x = m[k], best = lower.includes(k) && ids.every((o) => r.methods[o][k] == null || !(r.methods[o][k] < x)) && x != null;
        return `<td class="${k === "max_rhat" && x > 1.05 ? "alert" : best && k !== "max_rhat" ? "best" : ""}">${x == null ? "–" : typeof show === "function" ? show(x, m) : fmt(x, show ?? k)}</td>`;
      }).join("")}</tr>`; }).join("")}</tbody>`; }).join("")}</table>`);
  const percent = (x) => Math.round(100 * x) + "%";
  const allGpuCells = v.rows.flatMap((r) => Object.values(r.methods));
  const gpuTimingFields = [
    ["compile_s", "Compile", seconds],
    ["warmup_s", "Warmup", seconds],
    ["sample_s", "Sampling", seconds],
    ["total_s", "Total", seconds],
  ].filter(([k]) => allGpuCells.some((m) => Number.isFinite(m?.[k])));
  return section("Errors and time", "Distance from the reference posterior, lower is better. The last two columns show how many moment tests passed at a loose and a strict tolerance. Best errors and times in bold.",
    table([["mean_err", "Mean", "error"], ["spread_err", "Spread", "error"], ["tail_err", "Tail", "error"], ["asinh_mmd", "MMD", "error"], ...gpuTimingFields, ["wall_s", "Wall time", seconds],
      ["s_exploratory", "Within 0.25", percent], ["s_standard", "Within 0.10", percent]])) +
  section("Diagnostics", CLEAN + " R̂ and ESS are the worst over all coordinates.",
    table([["seeds", "Clean runs", (_, m) => { return verdict(m) ? ratio(m) : "–"; }], ["max_rhat", "R̂"], ["min_ess_bulk", "Bulk ESS"], ["min_ess_tail", "Tail ESS"], ["ok", "Finished runs", esc], ["precision", "Precision", (x) => esc(String(x).toUpperCase())]]));
}
function calibration(v) {
  const ids = ordered(v);
  const body = v.rows.map((r) => `<tr><th scope="row">${esc(label(r))}</th>${ids.map((id, i) => {
    const x = valueOf(r.methods[id], "coverage_90");
    return x == null ? absent(v, i, "–", "Not run or not applicable") : `<td class="${divider(v, i)}" ${tint(1 - Math.abs(x - 0.9) / 0.3)}>${Math.round(100 * x)}%</td>`;
  }).join("")}</tr>`).join("");
  const cases = esc(v.rows[0].protocol?.n_eval);
  return section("Diagnostics", `How often a 90% interval contains the true value. Stronger colour is closer to 90%.${cases ? ` Each number comes from ${cases} test cases, so small gaps mean little.` : ""}`,
    scroller(`<table class="shaded tight">${tableHead(v, "Model", ids)}<tbody>${body}</tbody></table>`));
}
function pairedSection(v) {
  const forest = v.family === "pfn" ? charts.forest(v.rows) : "";
  const own = v.rows[0].track === "blind" ? "PFN Auto" : "PFN v2";
  return forest && section(`Difference from TabPFN v2`, `Energy score of ${own} minus native TabPFN v2 on the same tasks. Left of zero favours ${own}. An interval that includes zero does not separate the two.`, forest);
}
function unwarned(v) {
  const share = (x) => x ? `${plural(x.k, "silent failure")} among ${fmt(x.n, "count")}<small>${(100 * x.low).toFixed(1)}–${(100 * x.high).toFixed(1)}%</small>` : "–";
  const body = ordered(v).map((id) => {
    const h = EvalResults.diagnosticHealth(v.rows.map((r) => r.methods[id]));
    return h.clean + h.warnings ? `<tr><th scope="row">${fullName(v, id)}</th><td>${share(h.amongClean)}</td><td>${share(h.all)}</td></tr>` : "";
  }).join("");
  return body && fold("unwarned", "Silent failures with their uncertainty", `<p>A silent failure passed its diagnostics but failed the smallest accuracy test or had a Bias-ESS of 2 or less, so it was still inaccurate. The range is a 95% Wilson interval and is descriptive, because runs share models.</p>` +
    scroller(`<table class="plain"><thead><tr><th scope="col">Sampler</th><th scope="col">Clean runs</th><th scope="col">All runs</th></tr></thead><tbody>${body}</tbody></table>`));
}
function walltimeSummary(v) {
  const phaseKeys = [
    ["compile_s", "Compile"],
    ["warmup_s", "Warmup"],
    ["sample_s", "Sampling"],
    ["total_s", "Total"],
  ];
  const allCells = v.rows.flatMap((r) => Object.values(r.methods));
  if (!phaseKeys.some(([k]) => allCells.some((m) => Number.isFinite(m?.[k])))) return "";
  const ids = ordered(v);
  const cols = [...phaseKeys, ["wall_s", "Wall time"]];
  const body = ids.map((id) => {
    const cells = v.rows.map((r) => r.methods[id]).filter(Boolean);
    if (!cells.length) return "";
    return `<tr><th scope="row">${fullName(v, id)}</th>${cols.map(([k]) => {
      const med = EvalResults.distribution(cells, k).median;
      return `<td>${med == null ? "–" : seconds(med)}</td>`;
    }).join("")}</tr>`;
  }).join("");
  return body && fold("walltime", "Walltime breakdown",
    "<p>Median seconds per sampler across models in this view: model compile/JIT, warmup adaptation, post-warmup sampling, and end-to-end total. A dash means the phase was not recorded.</p>" +
    scroller(`<table class="plain"><thead><tr><th scope="col">Sampler</th>${cols.map(([, title]) => `<th scope="col">${title}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`));
}
function suite(v) {
  if (v.tab === "gpu") return results(v) + gpuTables(v);
  if (v.tab === "simulation") return results(v) + pairedSection(v) + calibration(v);
  return modeLegend(v) + results(v) + heldOut(v) + paperBenchmarks() + diagnostics(v);
}

/* ---------- versions ---------- */
const times = (x) => (x == null ? "–" : (x > 0 && x < 0.01 ? "<0.01" : fmt(x, "ratio")) + "×");
function versions(v) {
  const { versions: list, targets } = versionData();
  const groups = cpuTabs.map((tab) => ({ tab, all: targets.some((r) => sectionOf(r) === tab), rs: v.rows.filter((r) => sectionOf(r) === tab) })).filter((g) => g.all);
  const ids = new Set(list.map((x) => x.id));
  const kind = (id) => id.endsWith("-blackbox") ? "black" : id.endsWith("-whitebox") || ids.has(id + "-blackbox") ? "white" : "";
  const newest = [...list].reverse();
  const heading = (x) => `${kind(x.id) ? mark(kind(x.id)) : `<i class="mark blank"></i>`}${esc((x.label ?? x.id).replace(/-(black|white)box$/, ""))}`;
  const head = `<thead><tr><th scope="col">Version</th>${groups.map((g) => `<th scope="col">${esc(tabs[g.tab].name)}</th>`).join("")}</tr></thead>`;
  const progress = new Map(newest.map((x) => [x.id, groups.map((g) => EvalResults.versionProgress(g.rs, x.id, v.key))]));
  const strengths = groups.map((_, i) => EvalResults.heat(newest.map((x) => progress.get(x.id)[i].median)));
  const body = newest.map((x, row) => {
    const open = s.open === x.id;
    return `<tr><th scope="row"><button data-model="${esc(x.id)}" aria-expanded="${open}" title="${esc([x.label ?? x.id, x.git_sha, x.budget_note].filter(Boolean).join(", "))}">${heading(x)}</button></th>
      ${progress.get(x.id).map((p, i) => p.n ? `<td ${heatCell(strengths[i][row])}>${times(p.median)}<small>${p.ahead} of ${p.n} ahead</small></td>` : `<td class="absent">N/A</td>`).join("")}</tr>
      ${open ? `<tr class="expanded"><td colspan="${groups.length + 1}">${versionDetail(v, x, groups, kind(x.id))}</td></tr>` : ""}`;
  }).join("");
  const every = scroller(`<table class="plain"><thead><tr><th scope="col">Model</th>${list.map((x) => `<th scope="col">${esc(x.label ?? x.id)}</th>`).join("")}<th scope="col">nutpie</th></tr></thead>
    <tbody>${groups.flatMap((g) => g.rs).map((r) => { const xs = list.map((x) => versionMeasure(r.versions?.[x.id], v.key)), top = Math.max(...xs.filter(Number.isFinite), 0);
      return `<tr><th scope="row">${esc(label(r))}</th>${xs.map((x) => `<td class="${x != null && x === top ? "best" : ""}">${fmt(x, v.key)}</td>`).join("")}<td>${fmt(versionMeasure(r.nutpie, v.key), v.key)}</td></tr>`; }).join("")}</tbody></table>`);
  return section("Results", `${v.options[v.key][1]} as a multiple of nutpie on the same model, then the median over each suite. Above 1× is better than nutpie, and a failed run counts as zero. Stronger colour is closer to the best version in the column. Select a version to see every model.`,
    `<div class="legend"><span>${mark("white")}${doc("passes", "White-box")}</span><span>${mark("black")}${doc("cascade", "Black-box")}</span></div>` +
    heatKey(v.key) + scroller(`<table class="shaded versions">${head}<tbody>${body}</tbody></table>`) + fold("versions", "Every model and version", every)) +
  section("Diagnostics", "Share of clean runs. " + CLEAN, scroller(`<table class="shaded versions">${head}<tbody>${newest.map((x) =>
    `<tr><th scope="row">${heading(x)}</th>${progress.get(x.id).map((p) => p.n ? shareCell(p.clean) : `<td class="absent">N/A</td>`).join("")}</tr>`).join("")}</tbody></table>`));
}
function versionDetail(v, x, groups, kind) {
  const ratio = (r) => { const a = versionMeasure(r.versions?.[x.id], v.key), b = versionMeasure(r.nutpie, v.key); return a == null || !(b > 0) ? null : a / b; };
  const scale = charts.scale("ratio", groups.flatMap((g) => g.rs.map(ratio)));
  const status = { flagged: "not all runs clean", silent_fail: "inaccurate", abstain: "abstained", timeout: "timed out", crash: "crashed" };
  return `${keyFor(v.rows.filter((r) => r.versions?.[x.id]).map((r) => versionVerdict(r.versions[x.id])), medianKey)}
    <div class="rows"><div class="row sub row-head"><span>Model</span>${charts.axis(scale)}<span class="num">${esc((x.label ?? x.id).replace(/-(black|white)box$/, ""))}</span><span class="num">nutpie</span><span class="num">Clean runs</span><span></span></div>
    ${groups.flatMap((g) => g.rs.filter((r) => r.versions?.[x.id]).map((r) => {
      const c = r.versions[x.id], runs = versionVerdict(c);
      const route = typeof c.kernel === "string" ? c.kernel : Object.entries(c.kernel ?? {}).map(([k, n]) => k + "×" + n).join("+");
      return `<div class="row sub" title="${esc([kernel(route), Number.isFinite(c.wall_s) && seconds(c.wall_s), Number.isFinite(c.evals) && fmt(c.evals, "evals") + " evaluations", Number.isFinite(c.max_rhat) && "R̂ " + c.max_rhat.toFixed(3)].filter(Boolean).join(", "))}">
        <span class="name">${esc(label(r))}${status[c.status] ? ` <small class="aside alert">${status[c.status]}</small>` : ""}</span>
        ${charts.dots(scale, [{ kind: (kind || "own") + " solo", value: ratio(r) }], 1)}
        <span class="num">${fmt(versionMeasure(c, v.key), v.key)}</span><span class="num quiet">${fmt(versionMeasure(r.nutpie, v.key), v.key)}</span>
        <span class="num">${runs ? pill(runs) : "–"}</span><span></span></div>`;
    })).join("")}</div><p class="caption">The scale shows the multiple of nutpie, with 1× marked. This table stores the median R̂ and divergences of each cell, so “converged” means that the median run did.</p>`;
}

/* ---------- how it was run and scored ---------- */
function budgetLine(b, lane) {
  const count = (n) => n.toLocaleString("en-US");
  const rule = EvalResults.peerRule(b, rows.filter((r) => r.lane === lane && r.suite < 2));
  if (rule === "Default schedules") {
    const details = b.package_defaults
      ? [
          "native peer defaults",
          b.n_draws && "Cascade " + count(b.n_draws) + " draws",
          "uncapped metered evals, no wall timeout",
        ].filter(Boolean)
      : [
          b.warmup && count(b.warmup) + " peer warmup/chain",
          b.n_draws && count(b.n_draws) + " kept draws",
          "uncapped metered evals, no wall timeout",
        ].filter(Boolean);
    return `<strong class="badge">${rule}</strong> ${esc(details.join(", "))}`;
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
  ].filter(Boolean).join(", "))}`;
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
function machineFacts(data) {
  const { host = {}, engine = {}, gpu = {} } = data.provenance ?? {};
  const sha = engine.git_sha ?? engine.numenomics_git_sha ?? data.numenomics_git_sha;
  const cores = host.host_physical_cores !== undefined
    ? host.host_physical_cores
    : (host.cpu_cores ?? host.physical_cores ?? host.cpu_count);
  const device = host.gpu_model || gpu.nvidia_smi?.split(",")[0];
  return [
    ["Engine", [engine.version ?? engine.numenomics_version, sha && "commit " + String(sha).slice(0, 10)].filter(Boolean).join(", ")],
    ["Hardware", [host.cpu_model, cores && plural(cores, "core"), host.logical_cpus && host.logical_cpus + " logical CPUs", device].filter(Boolean).join(", ") ||
      (typeof data.hardware === "string" ? data.hardware : data.hardware_badge ?? data.hardware_profile)],
  ].map(([name, text]) => [name, esc(text)]);
}
function provenance(data) {
  const { budget, scoring } = data.provenance ?? {};
  const seeds = data.paper_evals?.n_seeds;
  const facts = [
    ["Release", esc([data.label?.split(" — ")[0] ?? data.rev, data.date].filter(Boolean).join(", "))],
    ...machineFacts(data),
    ["Scoring", esc([scoring?.split(":")[0], seeds && seeds + " runs per model"].filter(Boolean).join(", "))],
  ].filter(([, text]) => text).map(([name, text]) => `<div><dt>${name}</dt><dd>${text}</dd></div>`).join("");
  const rules = budgetStrip(budget);
  return facts || rules ? `<dl class="facts">${facts}${rules ? `<div><dt>Budget</dt><dd>${rules}</dd></div>` : ""}</dl>` : "";
}
function scoringText(v) {
  const drawn = v.rows.flatMap((r) => Object.values(r.methods ?? {})).find((m) => m?.n_draws)?.n_draws;
  const ladder = EvalResults.iidSizesFor(drawn ?? current.data.provenance?.iid_sizes?.Precision ?? 1000);
  const cap = v.tab === "gpu" && drawn ? drawn : ladder.Precision;
  const n = cap.toLocaleString("en-US");
  return `<p>Bias-ESS takes the worst of 64 hidden functionals. For each one, the referee divides its reference variance by the mean squared error, estimated across runs with two independent halves of the reference. It cannot exceed ${n}. “Weakest on” names the group of the limiting functional.</p>
    <p>Debiased Bias-ESS picks the worst functional on all other runs, averages its risk on the run left out, then inverts that average. Mean risk averages over all 64 functionals.</p>
    <p>“Matches i.i.d. at” compares one run with <i>n</i> independent draws from the reference, for <i>n</i> = ${[ladder.Precision, ladder.Standard, ladder.Intermediate, ladder.Exploratory].map((x) => x.toLocaleString("en-US")).join(", ")}. A run passes if five discrepancies all fall within their conformal limits at α = 0.05: whitened means, rank copula, sliced W₁, asinh-MMD² and mode or tail mass. The table shows the median over runs. A pass means the test could not tell the run from that sample.</p>
    <p>Rates divide by the median wall time or the median number of evaluations. Failed diagnostics never change a score.</p>`;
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
  ]
    .filter(([, value]) => value != null)
    .map(([name, value]) => `<b>${name}</b> ${esc(describe(value))}`);
  return `<details data-fold="scoring"><summary>How these scores are measured</summary>
    ${bank.length ? `<p>${bank.join(", ")}</p>` : ""}
    ${settings.length ? `<p>${settings.join(", ")}</p>` : ""}
    <p>Each estimator uses the same frozen simulation bank for a given task. Simulator-only SBI exposes the bank, parameter support bounds and observation schema.</p>
    <p>Training time is in seconds. Inference time is in milliseconds per observation. Where reported, the 1,000-observation cost combines training and inference at that workload.</p>
    <p>Energy skill is 1 − ES / ES<sub>prior</sub>. The prior-only control supplies the baseline and is excluded from Best. Held-out log <i>q</i> scores the density at the true parameters when available. Reference C2ST compares posterior draws to reference draws (0.500 is indistinguishable).</p>
    <p>Ridge Gaussian fits a conditional Gaussian by polynomial ridge regression.${track === "amortized" ? " The + suffix marks estimators polished with a joint log-density oracle. Prism raw uses no oracle." : ""}</p>
    </details>`;
}
function pfnProtocol() {
  const draws = current.data.pfn_ppd?.provenance?.draws ?? current.data.draws;
  return `<details data-fold="scoring"><summary>How these scores are measured</summary>
    <p>Standard tabular foundation models predict marginal response distributions independently for each query row, discarding shared epistemic parameter uncertainty across a test block. <code>NumenomicsPFN</code> (<code>numenomics-sbi</code>) conditions analytically and via Laplace/importance quadrature on visible context observations, emitting both a continuous elliptical-mixture process (with an 80/20 protected learned residual) and an anchored 2<sup>24</sup>-ticket dyadic De Finetti law (<code>NumenomicsPFNDyadic</code>).</p>
    <p>On <b>Declared structural</b> families, structural priors, likelihood families and media lag designs are visible to Bayesian and HMC solvers while external tabular foundation models (<code>TabPFN v2</code>, <code>TabPFN Balanced</code>, <code>EpICL</code>, <code>NGBoost</code>) condition on the visible feature matrix or media lag histories under supplied pretrained checkpoints. Four families include counterfactual policy linear contrasts (cumulative interrupted-series lift, simplex-donor synthetic control and adstock-Hill media ROAS).</p>
    <p>On <b>Blind discovery</b> families, group identifiers, timestamps and structural tags are stripped so every contender receives identical scrambled raw tables. <code>NumenomicsPFNAuto</code> performs context-only Bayesian model averaging across conjugate ridge, stationary and polynomial-interaction Gaussian processes, lattice-clock AR(1) regression kernels and heteroscedastic Student-<i>t</i><sub>3</sub> scale banks.</p>
    <p>Energy score${draws ? " (from " + esc(draws) + " joint predictive draws)" : ""} and joint negative log-likelihood per query response evaluate joint predictions. Marginal CRPS and 90% central interval coverage evaluate one-dimensional marginals. Compact rank transport (<code>TabPFN Balanced</code>) preserves all 5,000 native TabPFN marginals exactly while coupling shared quantile strata; when coupling strength reaches 1, incompatible strata assign zero joint density (shown as ∞).</p>
    </details>`;
}
function background(v) {
  const scoring = v.family === "sbi" ? sbiProtocol(v.rows[0]) : v.family === "pfn" ? pfnProtocol() : fold("scoring", "How Bias-ESS is measured", scoringText(v));
  return `<section class="background">${fold("run", "How this was run", provenance(current.data))}${scoring}</section>`;
}

function render() {
  const v = view();
  const open = new Set(Array.from($("main").querySelectorAll?.("details[open]") ?? [], (d) => d.dataset.fold));
  $("main").innerHTML = navigation() + controls(v) +
    (v.tab === "overview" ? overview(v) : v.tab === "versions" ? versions(v) : suite(v)) + background(v);
  for (const d of $("main").querySelectorAll?.("details") ?? []) d.open = open.has(d.dataset.fold);
  const tabs = $("main").querySelector?.(".tabs");
  const active = tabs?.querySelector('[aria-pressed="true"]');
  if (active) tabs.scrollLeft = active.offsetLeft - tabs.offsetLeft - (tabs.clientWidth - active.offsetWidth) / 2;
  scrollCues();
  if (s.open && v.family === "ess") showSources();
}
/* The sources load when a reader first opens a model. They fill their places without a redraw. */
let loading = null;
async function showSources() {
  if (!sources || sources instanceof Error) {
    loading ??= fetchText("model_sources.json").then(JSON.parse).catch((error) => (error instanceof Error ? error : new Error(error)));
    sources = await loading;
    loading = null;
  }
  const r = view().rows.find((x) => x.target === s.open), at = (name) => $("main").querySelector?.(`[data-slot="${name}"]`);
  if (!r) return;
  const source = at("source"), parity = at("parity"), text = EvalSource.parity(r, sources);
  if (source) source.innerHTML = EvalSource.panel(r, sources);
  if (parity && text) { parity.hidden = false; parity.querySelector("dd").innerHTML = text; }
  const link = source?.querySelector("[data-playground]");
  if (link) link.href = await EvalSource.playgroundUrl(r, sources, { name: label(r) }) ?? link.href;
}
async function copySource(button) {
  const r = view().rows.find((x) => x.target === s.open);
  const text = r && EvalSource.textOf(r, sources, button.dataset.copy);
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  } catch {
    // Without clipboard access, select the code so that the reader can copy it.
    getSelection().selectAllChildren(button.closest("figure").querySelector("code"));
    button.textContent = "Selected";
  }
  setTimeout(() => (button.textContent = "Copy"), 1800);
}
/* Fade the right edge of a tab strip or table while more of it is out of view. */
function scrollCues() {
  for (const el of $("main").querySelectorAll?.(".tabs, .scroll") ?? [])
    el.toggleAttribute("data-more", el.scrollWidth - el.clientWidth - el.scrollLeft > 1);
}
$("main").addEventListener?.("scroll", scrollCues, { capture: true, passive: true });
$("main").addEventListener?.("toggle", scrollCues, { capture: true });
globalThis.addEventListener?.("resize", scrollCues);
$("main").onclick = (ev) => {
  const b = ev.target.closest("button");
  if (!b || b.disabled || b.getAttribute("aria-disabled") === "true") return;
  const d = b.dataset;
  if (d.copy) return void copySource(b);
  if (d.retry) return void (sources = null, render());
  const v = view();
  const jump = d.model && !b.matches(".row, [aria-expanded]");
  if (d.tab) Object.assign(s, { tab: d.tab, open: d.model ?? null, run: null });
  else if (d.model) Object.assign(s, { open: s.open === d.model && !jump ? null : d.model, run: null });
  else if (d.pane) s.pane = d.pane;
  else if (d.run) s.run = d.run;
  else if (d.measure) s[v.family] = d.measure;
  else if (d.scope) s[v.tab === "simulation" ? "study" : "lane"] = d.scope;
  else if (d.prediction) s.prediction = d.prediction;
  else if (d.paper) s.paper = d.paper;
  else return;
  const offsets = Array.from(document.querySelectorAll(".scroll"), (x) => x.scrollLeft);
  render();
  if (!d.tab) document.querySelectorAll(".scroll").forEach((el, i) => (el.scrollLeft = offsets[i] ?? 0));
  if (jump) {
    const row = document.querySelector(".row.open");
    row?.scrollIntoView({ block: "center" });
    row?.focus({ preventScroll: true });
    return;
  }
  // The clicked element was redrawn. Return focus to its replacement.
  const [attr, id] = Object.entries(d).find(([k]) => k !== "w");
  const scope = d.tab ? ".tabs " : "";
  document.querySelector(`${scope}[data-${attr}="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
  const top = $("main").getBoundingClientRect().top;
  if (d.tab && top < 0) $("main").scrollIntoView({ block: "start" });
};

function archiveTable(data) {
  const body = data.summary
    .map(
      (q) => `<tr><th scope="row">${esc(q.label)}</th><td>${esc(q.headline)}</td>
    <td class="left">${esc(q.criterion)}</td><td class="left">${esc(q.sub)}</td></tr>`,
    )
    .join("");
  return `<div class="note"><b>Archived v0.3</b><span>These runs used self-diagnostics (R̂, divergences and bulk ESS). They predate Referee v2 and use a different scoring protocol.</span></div>
    <div class="block-head"><h2>${esc(data.label)}</h2><span class="caption">${esc(data.rev)}, ${esc(data.date)}, ${esc(data.hardware_badge)}</span></div>
    <div class="scroll"><table class="plain archived"><thead><tr><th class="left">Measure</th><th>Result</th>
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
  return `<div class="block-head"><h2>Local apin results</h2><span>${esc(release.hardware)}</span></div>
    <div class="scroll"><table class="plain archived"><thead><tr><th class="left">Target</th><th class="left">Engine</th>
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
  const previous = { current, rows, s: { ...s } };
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
    if (rows.length) {
      // Keep the reader's place when they switch between releases.
      if (file || !inTab(s.tab).length) s = { ...state(), tab: Object.keys(tabs).find((tab) => inTab(tab).length) };
      render();
    } else $("main").innerHTML = table;
    if (!file) publishedRev = rev;
    $("local").hidden = !file;
    $("filename").textContent = file?.name ?? "";
    $("source").textContent = file ? "Local file, " + file.name
      : [data.label?.split(" — ")[0] ?? rev, data.date].filter(Boolean).join(", ");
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
    let source = !file && (data.prism_sbi || data.pfn_ppd || data.cascade_versions || data.reactive_retry) ? EvalResults.serializeBundle(data) : text;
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
      const title = r.archived ? r.rev + ", " + releaseLabel : releaseLabel + ", " + r.date;
      $("release").add(new Option(title, r.rev));
    }
    if (request !== version) return;
    await loadRelease(manifest.default_rev);
  } catch {
    if (!current) $("main").textContent = "Release list unavailable. Inspect a local JSON file or reload to try again.";
  }
}
start();
