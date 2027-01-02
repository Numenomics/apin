const { readFileSync } = require("node:fs");
const { runInNewContext } = require("node:vm");
const { join } = require("node:path");
const { createHash } = require("node:crypto");
const { test } = require("node:test");
const assert = require("node:assert/strict");
const {
  completion,
  allPass,
  atlasCompletion,
  isApinRunPayload,
  adaptApinRunRecords,
  normalizeRelease,
  readRelease,
  serializeBundle,
  laneName,
  lanesFor,
  peerRule,
  reportGroups,
  reportStats,
  iidSizesFor,
  restoreArchive,
  benchmarkRows,
  distribution,
  diagnosticHealth,
  wilson,
  measure,
  standing,
  winners,
  engineName,
  certified,
  outcome,
  iidLabel,
  iidSize,
  versionMeasure,
  versionStanding,
  versionProgress,
  sectionOf,
  ownMethods,
  pairedRisk,
  cleanRuns,
  verdict,
  versionVerdict,
  HEAT_DECADES,
  heat,
  costs,
  costGap,
  comparable,
  runCostGap,
  runsOf,
} = require("../web/results.js");
const v0100 = require("../web/data/releases/v0.10.0.json");
const v090 = require("../web/data/releases/v0.9.0.json");
const v081 = require("../web/data/releases/v0.8.1.json");
const v080 = require("../web/data/releases/v0.8.0.json");
const v072 = require("../web/data/releases/v0.7.2.json");
const v072PrismSbi = require("../web/data/releases/v0.7.2_prism_sbi.json");
const v072PfnPpd = require("../web/data/releases/v0.7.2_pfn_ppd.json");
const v071 = require("../web/data/releases/v0.7.1.json");
const v052 = v072;
const v052PrismSbi = v072PrismSbi;
const v052PfnPpd = v072PfnPpd;
const manifest = require("../web/data/releases.json");

test("completion counts observed runs, including partial results and timeouts", () => {
  const sampleTargets = [
    {
      locked_ood: false,
      methods: {
        cascade: { seeds: { status: ["ok", "ok", "incomplete"] } },
        peer: { seeds: { status: ["ok", "timeout", "crash"] } },
      },
    },
    {
      locked_ood: true,
      methods: {
        cascade: { seeds: { status: ["ok", "timeout", "incomplete"] } },
        peer: { seeds: { status: ["timeout", "timeout", "timeout"] } },
      },
    },
  ];
  assert.deepEqual(completion(sampleTargets, "cascade"), { totals: [3, 2, 1, 0], n: 6 });
  assert.deepEqual(completion(sampleTargets, "peer"), { totals: [1, 0, 4, 1], n: 6 });
  assert.deepEqual(
    completion(sampleTargets.filter((t) => t.locked_ood), "cascade").totals,
    [1, 1, 1, 0],
  );
  const sampleAtlas = {
    targets: ["a", "b"],
    cells: { a: { m: { ok_count: 10, n: 10 } }, b: { m: { ok_count: 8, n: 10 } } },
  };
  assert.deepEqual(atlasCompletion(sampleAtlas, "m"), [18, 20]);
});

test("every seed is stricter than a median or a completed run", () => {
  const sampleTargets = [
    { methods: { m: { gate: true, seeds: { seed: [0, 1], status: ["ok", "ok"], max_rhat: [1.0, 1.01], divs: [0, 0] } } } },
    { methods: { m: { gate: true, seeds: { seed: [0, 1], status: ["ok", "ok"], max_rhat: [1.0, 1.03], divs: [0, 0] } } } },
  ];
  assert.equal(sampleTargets.filter((t) => allPass(t.methods.m, 2)).length, 1);
  assert.equal(sampleTargets.filter((t) => t.methods.m.gate).length, 2);
});

test("missing diagnostics, failed or duplicate seeds cannot pass", () => {
  const good = { seed: [0, 1], status: ["ok", "ok"], max_rhat: [1, 1.01], divs: [0, 0] };
  assert.ok(allPass({ seeds: good }, 2));
  assert.ok(!allPass({ seeds: good }, 3));
  for (const change of [
    { seed: [0, 0] },
    { max_rhat: [1, null] },
    { divs: [0] },
    { status: ["ok", "incomplete"] },
  ]) {
    assert.ok(!allPass({ seeds: { ...good, ...change } }, 2));
  }
  // R-hat or divergences that were never recorded are null or absent, not 0
  assert.ok(
    !allPass(
      { seeds: { seed: [0, 1], status: ["ok", "ok"], max_rhat: [null, null], divs: [null, null] } },
      2,
    ),
  );
  assert.ok(!allPass({ seeds: { seed: [0, 1], status: ["ok", "ok"] } }, 2));
});

test("apin run.json adapter ingests single and multi-record payloads alongside schema 3 releases", () => {
  const schema3 = { schema: 3, rev: "sample", paper_evals: { targets: [] } };
  assert.equal(isApinRunPayload(schema3), false);
  assert.equal(normalizeRelease(schema3), schema3);

  const single = {
    id: "v3:cli:test1",
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "core",
    method: "defensive_is_bridge",
    method_summary: "Defensive mixture IS with bridge estimator.",
    s_exploratory: 1.0,
    s_standard: 0.933,
    s_precision: 0.767,
    primary_score: 0.933,
    wall_s_median: 0.5,
    evals_median: 2000,
    metrics: { target: "eight_schools", dim: 10, max_rhat: 1.004, divs: 0, min_ess: 400 },
  };
  assert.equal(isApinRunPayload(single), true);
  assert.equal(isApinRunPayload([single]), true);
  assert.equal(isApinRunPayload({ submissions: [single] }), true);

  const adapted = normalizeRelease(single);
  assert.equal(adapted.schema, 3);
  assert.equal(adapted.rev, "v3:cli:test1");
  assert.equal(adapted.source_format, "apin_run_json");
  assert.equal(adapted.paper_evals.n_targets, 1);
  assert.deepEqual(adapted.paper_evals.methods, ["defensive_is_bridge"]);
  const cell = adapted.paper_evals.targets[0].methods.defensive_is_bridge;
  assert.equal(cell.status, "ok");
  assert.equal(cell.gate, true);
  assert.equal(cell.ess_per_s, 800);
  assert.equal(cell.ess_per_kgrad, 200);
  assert.equal(cell.apin.primary_score, 0.933);
  assert.deepEqual(completion(adapted.paper_evals.targets, "defensive_is_bridge"), {
    totals: [1, 0, 0, 0],
    n: 1,
  });
  assert.equal(allPass(cell, 1), true);

  const second = {
    ...single,
    id: "v3:cli:test2",
    method: "claimed_only",
    primary_score: null,
    s_standard: null,
    claimed_primary_score: 0.75,
    claimed_wall_s: 1.2,
    metrics: undefined,
    claimed_metrics: { target: "eight_schools", dim: 10, max_rhat: 1.05, divs: 2 },
  };
  const multi = adaptApinRunRecords([single, second], { rev: "batch-1" });
  assert.equal(multi.rev, "batch-1");
  assert.equal(multi.paper_evals.n_targets, 1);
  assert.deepEqual(multi.paper_evals.methods, ["defensive_is_bridge", "claimed_only"]);
  assert.equal(multi.paper_evals.targets[0].methods.claimed_only.status, "unverified");
  assert.equal(multi.paper_evals.targets[0].methods.claimed_only.gate, false);
  assert.throws(() => normalizeRelease({ bogus: true }), /Unsupported benchmark JSON/);
});

test("v0.7.2 completion counts every run across CPU and GPU lanes", () => {
  const { targets: bakeoff } = normalizeRelease(v052).paper_evals;
  assert.deepEqual(completion(bakeoff, "numenomics"), { totals: [320, 0, 0, 0], n: 320 });
  assert.deepEqual(completion(bakeoff, "cascade_v06_blackbox"), { totals: [320, 0, 0, 0], n: 320 });
  assert.deepEqual(completion(bakeoff, "numenomics_gpu_t4"), { totals: [24, 0, 0, 0], n: 24 });
  assert.deepEqual(completion(bakeoff, "nutpie"), { totals: [320, 0, 0, 0], n: 320 });
  assert.deepEqual(completion(bakeoff, "walnutpie"), { totals: [320, 0, 0, 0], n: 320 });
  assert.equal(bakeoff.length, 43);
  assert.deepEqual(
    bakeoff.filter((t) => t.suite.startsWith("gpu-")).map((t) => t.suite),
    ["gpu-T4/dev", "gpu-T4/val", "gpu-T4/holdout"],
  );
});

test("v0.7.2 cells complete to schema 3 with measured diagnostics and safe sentinel handling", () => {
  assert.equal(v052.source_format, "apin_sota_bakeoff");
  assert.equal(v052.schema, 3);
  assert.equal(v052.rev, "v0.7.2");
  const norm = normalizeRelease(v052);
  const { targets: bakeoff } = norm.paper_evals;
  const cpu = bakeoff[0].methods.numenomics;
  const bb = bakeoff[0].methods.cascade_v06_blackbox;
  assert.equal(cpu.apin.access_contract, "whitebox");
  assert.equal(bb.apin.access_contract, "blackbox");
  assert.equal(engineName("cascade_v06_blackbox"), "Cascade (black-box)");
  assert.equal(cpu.n, 8);
  assert.equal(cpu.ok_count, 8);
  assert.equal(cpu.status, "ok");
  assert.deepEqual(cpu.seeds.seed, [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.equal(cpu.ran, 8);
  assert.ok(Number.isFinite(cpu.apin.bias_ess) && cpu.apin.bias_ess > 0);
  assert.ok(Number.isFinite(cpu.time_s) && cpu.time_s > 0);
  assert.equal(cpu.apin.bias_ess_per_s, cpu.apin.bias_ess / cpu.time_s);
  assert.ok(cpu.evals > 0);

  // evals == 0 is the "not recorded" sentinel, so those cells carry no per-seed evaluations
  const unrecorded = bakeoff[0].methods.pathfinder;
  assert.equal(unrecorded.evals, null);
  assert.equal("evals" in unrecorded.seeds, false);
  assert.ok(bakeoff[0].methods.cmdstan_diag_e.evals > 0);
  assert.equal("evals" in bakeoff[0].methods.cmdstan_diag_e.seeds, true);

  // SMC preserves separate gradient and density counts alongside total evaluations
  const smc = bakeoff[0].methods.blackjax_smc;
  assert.equal(smc.apin.evals_source, "sampler_steps");
  assert.ok(smc.apin.median_grad_evals > 0 && smc.apin.median_density_evals > 0);
  assert.equal(smc.apin.evals, smc.apin.median_grad_evals + smc.apin.median_density_evals);

  // negative evaluation sentinels normalize to null and never yield a negative rate
  const negAdapted = normalizeRelease({
    schema: "apin.run.v1",
    hardware_profile: "cpu-1",
    split: "dev",
    case_ids: ["toy_2d"],
    methods: ["nutpie"],
    per_case: {
      toy_2d: {
        nutpie: {
          bias_ess: { bias_ess: 120, worst_group: "mean" },
          median_wall_s: 1.5,
          median_evals: -1,
          median_grad_evals: -1,
          rungs: { Standard: 2 },
          median_n_rel: 250,
          reliability: "ok",
        },
      },
    },
  });
  const negCell = negAdapted.paper_evals.targets[0].methods.nutpie;
  assert.equal(negCell.evals, null);
  assert.equal(negCell.apin.evals, null);
  assert.equal(negCell.apin.bias_ess_per_1k_evals, null);

  // benchmarkRows() also normalizes schema-3 releases before extracting dashboard cells
  const negRows = benchmarkRows({
    schema: 3,
    source_format: "apin_sota_bakeoff",
    paper_evals: {
      targets: [
        {
          suite: "cpu-1/dev",
          target: "toy_2d",
          dim: 2,
          methods: {
            nutpie: {
              seeds: { status: ["ok", "ok"], time_s: [1, 1], evals: [-1, -1], divs: [null, null], max_rhat: [null, null] },
              min_ess: 120,
              apin: {
                bias_ess: 120,
                wall_s: 1,
                evals: -1,
                bias_ess_per_s: 120,
                bias_ess_per_1k_evals: -120000,
                rungs: "Standard×2",
                reliability: "ok",
              },
            },
          },
        },
      ],
    },
  });
  assert.equal(negRows[0].methods.nutpie.evals, null);
  assert.equal(negRows[0].methods.nutpie.bias_ess_per_1k_evals, null);
  assert.equal(measure(negRows[0].methods.nutpie, "bias_ess_per_1k_evals"), null);
  assert.equal(distribution([negRows[0].methods.nutpie], "bias_ess_per_1k_evals").median, null);

  // the GPU lane records 8 seeds with case-level medians
  const gpu = bakeoff.at(-1).methods.numenomics_gpu_t4;
  assert.equal(bakeoff.at(-1).dim, null);
  assert.equal(gpu.seeds.status.length, 8);
  assert.equal(gpu.apin.arena, "posterior");
});

test("v0.7.2 ratios compare like with like on Bias-ESS across all 40 CPU and 3 GPU targets", () => {
  const { targets: bakeoff, rel_summary } = v052.paper_evals;
  const cpu = bakeoff.filter((t) => t.suite.startsWith("cpu-"));
  assert.ok(cpu.every((t) => Object.keys(t.rel).every((k) => k === "nutpie")));
  assert.ok(
    bakeoff
      .filter((t) => t.suite.startsWith("gpu-"))
      .every((t) => Object.keys(t.rel).every((k) => k === "blackjax_nuts_t4")),
  );
  const skipped = cpu.filter((t) => !t.rel.nutpie).map((t) => `${t.suite} ${t.target}`);
  assert.deepEqual(skipped, []);
  const first = cpu[0];
  const fromRounded = first.methods.numenomics.min_ess / first.methods.nutpie.min_ess;
  assert.ok(Math.abs(first.rel.nutpie.min_ess / fromRounded - 1) < 1e-4);
  assert.equal(rel_summary.nutpie.min_ess.n, 40);
  assert.equal(rel_summary.blackjax_nuts_t4.min_ess.n, 3);
});

test("v0.7.2 friends split into 110 applied/textbook rows and 60 BNN predictions", () => {
  const f = normalizeRelease(v052).friends;
  assert.equal(f.n_classical, 11);
  assert.equal(f.n_nn, 6);
  assert.equal(f.classical.length, 110);
  assert.equal(f.nn_bnn.length, 60);
  const classicModels = [
    "friends_few_group_j4",
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
  ];
  const textbookModels = [
    "friends_horseshoe_sparse",
    "friends_pk_ode_hier",
    "friends_meas_error_missing",
    "friends_dyadic_network",
    "friends_weibull_survival",
    "friends_mrp_crossed_logistic",
    "friends_hmm_regime",
  ];
  assert.deepEqual(f.classical_models, [...classicModels, ...textbookModels]);
  assert.deepEqual(f.nn_datasets, [
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
    "bnn_sinusoidal_tanh3",
    "bnn_forest_fire_tanh3",
    "bnn_diabetes_tanh3",
  ]);
  for (const model of classicModels)
    assert.equal(f.classical.filter((r) => r.model === model).length, 10);
  for (const model of textbookModels)
    assert.equal(f.classical.filter((r) => r.model === model).length, 10);
  assert.deepEqual(
    f.classical.filter((r) => r.rel).map((r) => r.model),
    [...classicModels, ...textbookModels],
  );
  assert.ok(
    f.classical.filter((r) => r.rel).every((r) => r.method === "numenomics" && r.rel.nutpie.min_ess > 0),
  );
  const gpFunnel = f.classical.find(
    (r) => r.model === "friends_gp_lengthscale_funnel" && r.method === "numenomics",
  );
  assert.equal(gpFunnel.seeds.status.length, 8);
  assert.equal(gpFunnel.status, "ok");
  for (const r of f.nn_bnn) {
    assert.equal(r.dim, null);
    assert.equal(r.model, r.dataset);
    const keys = r.dataset.startsWith("bnn_")
      ? ["nll", "elpd", "ece", "rmse", "coverage90"]
      : ["acc_pct", "nll", "elpd", "ece", "brier"];
    for (const key of keys)
      assert.equal(typeof r[key], "number", `${r.dataset}/${r.method} ${key}`);
    assert.equal(typeof r.timeout, "boolean");
  }
});

test("release index defaults to v0.10.0 with v0.9.0, v0.8.1, v0.8.0, v0.7.2, v0.7.1, v0.7.0, v0.6.2, v0.6.0, v0.5.3, and v0.5.2 archived", () => {
  assert.equal(manifest.releases.length, 11);
  const [latest, ...archived] = manifest.releases;
  assert.equal(manifest.default_rev, "v0.10.0");
  assert.equal(manifest.baseline_rev, undefined);
  assert.equal(latest.rev, "v0.10.0");
  assert.equal(latest.archived, false);
  assert.deepEqual(archived.map((r) => r.rev), ["v0.9.0", "v0.8.1", "v0.8.0", "v0.7.2", "v0.7.1", "v0.7.0", "v0.6.2", "v0.6.0", "v0.5.3", "v0.5.2"]);
  assert.ok(archived.every((r) => r.archived === true));
  assert.equal(require(`../web/data/releases/${latest.rev}.json`).source_format, "apin_sota_bakeoff");
  assert.deepEqual(latest.summary, v0100.summary);
  assert.deepEqual(archived[0].summary, v090.summary);
});

test("v0.10.0 exports all 32 m0pad CPU + 3 GPU + 13 Cross-PPL targets, delta-sweep provenance, exact v0.9.0 competitor parity, and companions", () => {
  assert.equal(v0100.rev, "v0.10.0");
  assert.equal(v0100.date, "2027-01-02");
  assert.equal(v0100.provenance.engine.numenomics_git_sha, "84a2f833a6b73b6f2cff53282ca3377a635b1a3c");
  assert.equal(v0100.provenance.engine.worker_sha256, "cc713056f362bd6868ef2b6721d7796f9fa25c985638fbfb881ac887eb27ea18");
  assert.equal(v0100.provenance.engine.apin_git_sha, "af8629ad");
  assert.equal(v0100.provenance.host.hostname, "m0pad");
  assert.equal(v0100.provenance.host.host_physical_cores, 6);
  assert.equal(v0100.provenance.host.logical_cpus, 12);
  assert.equal(v0100.provenance.host.throttle_events, 0);
  assert.equal(v0100.provenance.delta_sweep.competitor_archive_rev, "v0.9.0");
  assert.equal(v0100.provenance.delta_sweep.competitor_archive_numenomics_sha.slice(0, 8), "ca804b87");
  assert.equal(v0100.provenance.delta_sweep.competitor_archive_splits.length, 8);
  assert.deepEqual(v0100.provenance.delta_sweep.carried_over_companions, [
    "competitor_baselines",
    "gpu_t4",
    "pfn_ppd",
    "prism_sbi",
    "reactive_retry",
  ]);
  assert.equal(v0100.provenance.delta_sweep.calibration_probe.v010_n_shards, 45);
  assert.equal(v0100.provenance.carried_over.gpu_t4.carried_over_from_rev, "v0.9.0");
  assert.equal(v0100.provenance.carried_over.gpu_t4.n_targets, 3);
  assert.equal(v0100.provenance.carried_over.prism_sbi.carried_over_from_rev, "v0.9.0");
  assert.equal(v0100.provenance.carried_over.pfn_ppd.carried_over_from_rev, "v0.9.0");
  assert.equal(v0100.provenance.carried_over.reactive_retry.carried_over_from_rev, "v0.9.0");
  assert.match(v0100.provenance.methodology_note, /84a2f833/);
  assert.match(v0100.provenance.methodology_note, /ca804b87/);
  assert.match(v0100.provenance.methodology_note, /2270 MHz/);
  assert.match(v0100.provenance.methodology_note, /0\.0031%–0\.971%/);
  assert.match(v0100.provenance.methodology_note, /0\.04535–0\.04684s/);
  assert.match(v0100.provenance.methodology_note, /GPU T4 targets/);
  const v010Prism = require("../web/data/releases/v0.10.0_prism_sbi.json");
  const v010Pfn = require("../web/data/releases/v0.10.0_pfn_ppd.json");
  assert.equal(v010Prism.provenance.carried_over_from_rev, "v0.9.0");
  assert.match(v010Prism.provenance.carried_over_note, /9b07f01d8681979262bc6e2a34755d9411e8df62/);
  assert.equal(v010Pfn.provenance.carried_over_from_rev, "v0.9.0");
  assert.match(v010Pfn.provenance.carried_over_note, /9b07f01d8681979262bc6e2a34755d9411e8df62/);
  const rawText = readFileSync(join(__dirname, "../web/data/releases/v0.10.0.json"), "utf8");
  assert.doesNotMatch(rawText, /\/home\//);
  assert.doesNotMatch(rawText, /\b(?:pdb_)?priv_/i);
  assert.equal(v0100.paper_evals.n_targets, 35);
  assert.equal(v0100.paper_evals.n_ood_targets, 9);
  assert.equal(v0100.paper_evals.n_sealed_holdout_targets, 2);
  assert.equal(v0100.paper_evals.n_seeds, 4);
  const v010Rows = benchmarkRows(v0100);
  const bySection = Object.fromEntries(
    ["synthetic", "posteriordb", "applied", "bnn", "gpu"].map((s) => [s, v010Rows.filter((r) => sectionOf(r) === s).length]),
  );
  assert.deepEqual(bySection, { synthetic: 5, posteriordb: 15, applied: 10, bnn: 2, gpu: 3 });
  assert.deepEqual(
    ownMethods(v010Rows.filter((r) => r.suite < 2)).map(({ id, name, mark }) => [id, name, mark]),
    [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]],
  );
  // Exact competitor parity against locked v0.9.0 release (modulo stripped stale paired_risk).
  const stripPairedRisk = (cell) => {
    const clone = structuredClone(cell);
    if (clone?.apin) delete clone.apin.paired_risk;
    return clone;
  };
  const v090ByKey = new Map(v090.paper_evals.targets.map((t) => [`${t.suite}:${t.target}`, t]));
  for (const t of v0100.paper_evals.targets) {
    if (!t.suite.startsWith("cpu-")) continue;
    const ref = v090ByKey.get(`${t.suite}:${t.target}`);
    assert.ok(ref, `missing v0.9.0 target ${t.target}`);
    for (const [m, cell] of Object.entries(t.methods)) {
      if (m === "numenomics" || m === "cascade_v06_blackbox") continue;
      assert.equal(cell.apin.paired_risk, undefined, `${t.target}/${m} must not carry stale v0.9.0 paired_risk`);
      assert.deepEqual(cell, stripPairedRisk(ref.methods[m]), `${t.target}/${m} drifted from v0.9.0`);
    }
  }
  // 13-model v09_pymc_jax Cross-PPL split is exported with compile-separated timing and v0.9.0 competitor parity.
  assert.equal(v0100.cross_ppl.n_targets, 13);
  assert.equal(v0100.cross_ppl.wall_s_includes_compile, false);
  const v090XpByTarget = new Map(v090.cross_ppl.targets.map((t) => [t.target, t]));
  for (const t of v0100.cross_ppl.targets) {
    const a = t.methods.numenomics.apin;
    assert.ok(typeof a.compile_s === "number" && a.compile_s >= 0);
    assert.ok(typeof a.sample_s === "number" && a.sample_s > 0);
    assert.ok(typeof a.total_s === "number" && a.total_s >= a.wall_s);
    const ref = v090XpByTarget.get(t.target);
    for (const [m, cell] of Object.entries(t.methods)) {
      if (m === "numenomics") continue;
      assert.deepEqual(cell, stripPairedRisk(ref.methods[m]), `cross_ppl ${t.target}/${m} drifted from v0.9.0`);
    }
  }
  // Thermal audit is recorded for all 8 CPU splits with 0 throttle events.
  const audits = Object.entries(v0100.provenance.thermal_audit);
  assert.equal(audits.length, 8);
  assert.ok(audits.every(([, a]) => a.throttle_events === 0));
  // Drawer, tabs, and reactive_retry companion render cleanly with v0.10.0.
  const render = viewer(bundle("v0.10.0"));
  const drawerHtml = render("posteriordb", { open: "pdb_garch11" });
  assert.match(drawerHtml, /Heat and clock/);
  assert.match(drawerHtml, /6 cores, 12 logical CPUs/);
  const overviewHtml = render("overview");
  assert.match(overviewHtml, /Reactive practitioner retry companion \(25 models\)/);
  // Cascade versions companion renames v0.9.0 -> v0.9.0-whitebox, preserves historical summaries verbatim,
  // and appends v0.10.0-blackbox and v0.10.0.
  const v010Versions = require("../web/data/releases/v0.10.0_cascade_versions.json");
  const v090VersionsPrev = require("../web/data/releases/v0.9.0_cascade_versions.json");
  assert.equal(v010Versions.latest, "v0.10.0");
  const vids = v010Versions.versions.map((v) => v.id);
  assert.ok(vids.includes("v0.9.0-whitebox") && vids.includes("v0.10.0-blackbox") && vids.includes("v0.10.0"));
  assert.equal(vids.at(-1), "v0.10.0");
  const v090InPrev = v090VersionsPrev.versions.find((v) => v.id === "v0.9.0");
  const v090InV010 = v010Versions.versions.find((v) => v.id === "v0.9.0-whitebox");
  assert.deepEqual(v090InV010.summary, v090InPrev.summary);
  // Reactive retry companion keeps default denominators untouched.
  const v010Retry = require("../web/data/releases/v0.10.0_reactive_retry.json");
  assert.equal(v0100.reactive_retry_file, "v0.10.0_reactive_retry.json");
  assert.equal(v010Retry.rev, "v0.10.0");
  assert.equal(v010Retry.n_cases, 36);
  assert.equal(v010Retry.n_cells, 564);
  assert.equal(v010Retry.n_missing, 0);
  assert.equal(v010Retry.throttle_events, 0);
});

test("v0.9.0 exports all 32 m0pad flat-2270 MHz CPU + 3 GPU + 13 Cross-PPL targets, 8 thermal audits, and cascade versions", () => {
  assert.equal(v090.rev, "v0.9.0");
  assert.equal(v090.date, "2026-12-31");
  assert.equal(v090.provenance.engine.numenomics_git_sha.slice(0, 8), "ca804b87");
  assert.equal(v090.provenance.host.hostname, "m0pad");
  assert.equal(v090.provenance.host.host_physical_cores, 6);
  assert.equal(v090.provenance.host.logical_cpus, 12);
  assert.equal(v090.provenance.host.throttle_events, 0);
  assert.match(v090.provenance.methodology_note, /2270 MHz/);
  assert.equal(v090.paper_evals.n_targets, 35);
  assert.equal(v090.paper_evals.n_ood_targets, 9);
  assert.equal(v090.paper_evals.n_sealed_holdout_targets, 2);
  assert.equal(v090.paper_evals.n_seeds, 4);
  const v090Rows = benchmarkRows(v090);
  const bySection = Object.fromEntries(
    ["synthetic", "posteriordb", "applied", "bnn", "gpu"].map((s) => [s, v090Rows.filter((r) => sectionOf(r) === s).length]),
  );
  assert.deepEqual(bySection, { synthetic: 5, posteriordb: 15, applied: 10, bnn: 2, gpu: 3 });
  assert.deepEqual(
    ownMethods(v090Rows.filter((r) => r.suite < 2)).map(({ id, name, mark }) => [id, name, mark]),
    [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]],
  );
  // 13-model v09_pymc_jax Cross-PPL split is exported with compile-separated timing attribution.
  assert.equal(v090.cross_ppl.n_targets, 13);
  assert.equal(v090.cross_ppl.wall_s_includes_compile, false);
  for (const t of v090.cross_ppl.targets) {
    const a = t.methods.numenomics.apin;
    assert.ok(typeof a.compile_s === "number" && a.compile_s >= 0);
    assert.ok(typeof a.sample_s === "number" && a.sample_s > 0);
    assert.ok(typeof a.total_s === "number" && a.total_s >= a.wall_s);
  }
  // Thermal audit is recorded for all 8 CPU splits (0 throttle events, <=0.50% clock spread).
  const audits = Object.entries(v090.provenance.thermal_audit);
  assert.equal(audits.length, 8);
  assert.equal(audits.filter(([, a]) => a.passed).length, 4);
  assert.ok(audits.every(([, a]) => a.throttle_events === 0 && a.max_freq_spread_pct <= 0.5));
  // Drawer and tabs render cleanly with v0.9.0 alongside v0.8.1 and v0.8.0.
  const render = viewer(bundle("v0.9.0"));
  const drawerHtml = render("posteriordb", { open: "pdb_garch11" });
  assert.match(drawerHtml, /Heat and clock/);
  assert.match(drawerHtml, /6 cores, 12 logical CPUs/);
  const bnnHtml = render("bnn");
  assert.match(bnnHtml, /<h2>Predictions<\/h2>/);
  assert.match(bnnHtml, /<h2>Benchmarks from the papers<\/h2>/);
  // Cascade versions companion renames v0.8.1 -> v0.8.1-whitebox, preserves historical paired nutpie
  // summaries verbatim, and appends v0.9.0-blackbox and v0.9.0 computed against v0.9.0's paired nutpie.
  const v090Versions = require("../web/data/releases/v0.9.0_cascade_versions.json");
  const v081VersionsPrev = require("../web/data/releases/v0.8.1_cascade_versions.json");
  assert.equal(v090Versions.latest, "v0.9.0");
  const vids = v090Versions.versions.map((v) => v.id);
  assert.ok(vids.includes("v0.8.1-whitebox") && vids.includes("v0.9.0-blackbox") && vids.includes("v0.9.0"));
  assert.equal(vids.at(-1), "v0.9.0");
  const v081InPrev = v081VersionsPrev.versions.find((v) => v.id === "v0.8.1");
  const v081InV090 = v090Versions.versions.find((v) => v.id === "v0.8.1-whitebox");
  assert.deepEqual(v081InV090.summary, v081InPrev.summary);
  assert.equal(v081InV090.summary.rel_nutpie, 1.17763);
  assert.equal(v081InV090.summary.rel_nutpie_wins, 15);
  assert.equal(v081InV090.summary.rel_nutpie_total, 19);
  assert.match(v090.cross_ppl.timing_note, /holds per run/);
  assert.match(v090.cross_ppl.timing_note, /seed medians/);
});

test("v0.9.0 Stage 4 reactive_retry companion exports 36/36 cases, 141 pairs, 564 cells without altering default denominators", async () => {
  const v090Retry = require("../web/data/releases/v0.9.0_reactive_retry.json");
  assert.equal(v090.reactive_retry_file, "v0.9.0_reactive_retry.json");
  assert.match(v090.provenance.reactive_retry_note, /36\/36 cases/);
  assert.match(v090.provenance.reactive_retry_note, /564\/564 cells/);
  assert.equal(v090Retry.n_cases, 36);
  assert.equal(v090Retry.n_case_method_pairs, 141);
  assert.equal(v090Retry.n_cells, 564);
  assert.equal(v090Retry.n_missing, 0);
  assert.equal(v090Retry.throttle_events, 0);
  assert.deepEqual(v090Retry.summary.stan_bnn, { n_cases: 25, n_pairs: 110, n_cells: 440 });
  assert.deepEqual(v090Retry.summary.cross_ppl, { n_cases: 11, n_pairs: 31, n_cells: 124 });
  assert.deepEqual(v090Retry.methods, [
    "blackjax_nuts_retry",
    "cmdstan_dense_e_retry",
    "cmdstan_diag_e_retry",
    "numpyro_retry",
    "nutpie_low_rank_retry",
    "nutpie_retry",
    "pymc_nutpie_low_rank_retry",
    "pymc_nutpie_retry",
  ]);
  for (const id of v090Retry.methods) {
    assert.match(engineName(id), /\(retry\)$/);
  }
  const taSum = v090Retry.provenance.thermal_audit_summary;
  assert.equal(taSum.n_cases, 36);
  assert.equal(taSum.n_passed, 14);
  assert.equal(taSum.n_pre_reboot_temp_delta, 6);
  assert.equal(taSum.n_post_reboot_idle_freq_dip, 15);
  assert.equal(taSum.n_no_sensor_file, 1);
  assert.equal(taSum.throttle_events, 0);

  // Loading reactive_retry companion attaches .retry on the 25 retried Stan/BNN CPU rows
  // while leaving primary default row.methods, winners, and coverage denominators identical.
  const bundledV090 = bundle("v0.9.0");
  const withoutRetry = benchmarkRows({ ...bundledV090, reactive_retry: undefined });
  const withRetry = benchmarkRows(bundledV090);
  const retriedRows = withRetry.filter((r) => r.retry && Object.keys(r.retry.methods).length > 0);
  assert.equal(retriedRows.length, 25);
  for (const r of withRetry) {
    assert.ok(Object.keys(r.methods).every((m) => !m.endsWith("_retry")));
  }
  assert.deepEqual(
    withRetry.map((r) => ({ target: r.target, suite: r.suite, methods: r.methods })),
    withoutRetry.map((r) => ({ target: r.target, suite: r.suite, methods: r.methods })),
  );

  // Drawer renders companion retry table for retried models and omits it for non-retried models.
  const render = viewer(bundledV090);
  const funnelDrawer = render("synthetic", { open: "exact_funnel_10d" });
  assert.match(funnelDrawer, /Reactive practitioner retry \(companion\)/);
  assert.match(funnelDrawer, /nutpie \(retry\)/);
  assert.match(funnelDrawer, /CmdStan diag \(retry\)/);
  const garchDrawer = render("posteriordb", { open: "pdb_garch11" });
  assert.doesNotMatch(garchDrawer, /Reactive practitioner retry \(companion\)/);
  const overviewHtml = render("overview");
  assert.match(overviewHtml, /Reactive practitioner retry companion \(25 models\)/);

  // readRelease + serializeBundle round-trip keeps reactive_retry inline and removes reactive_retry_file.
  const read = (file) => readFileSync(join(__dirname, "../web/data/releases", file), "utf8");
  const published = await readRelease(read("v0.9.0.json"), read);
  assert.equal(published.reactive_retry.n_cells, 564);
  const rehydrated = await readRelease(serializeBundle(published), () => assert.fail("Bundle must not fetch"));
  assert.equal(rehydrated.reactive_retry.n_cells, 564);
  assert.ok(!("reactive_retry_file" in rehydrated));
});

test("v0.8.1 exports all 32 m0pad flat-2270 MHz CPU + 3 GPU targets, thermal audit, forensic notes, and cascade versions", () => {
  assert.equal(v081.rev, "v0.8.1");
  assert.equal(v081.date, "2026-12-30");
  assert.equal(v081.provenance.engine.numenomics_git_sha.slice(0, 8), "5bbc285e");
  assert.equal(v081.provenance.host.hostname, "m0pad");
  assert.equal(v081.provenance.host.host_physical_cores, 6);
  assert.equal(v081.provenance.host.logical_cpus, 12);
  assert.equal(v081.provenance.host.throttle_events, 0);
  assert.match(v081.provenance.methodology_note, /2270 MHz/);
  assert.match(v081.provenance.forensic_note, /libscipy_openblas/);
  assert.equal(v081.full_native, undefined);
  assert.equal(v081.paper_evals.n_targets, 35);
  assert.equal(v081.paper_evals.n_ood_targets, 9);
  assert.equal(v081.paper_evals.n_sealed_holdout_targets, 2);
  assert.equal(v081.paper_evals.n_seeds, 4);
  const v081Rows = benchmarkRows(v081);
  const bySection = Object.fromEntries(
    ["synthetic", "posteriordb", "applied", "bnn", "gpu"].map((s) => [s, v081Rows.filter((r) => sectionOf(r) === s).length]),
  );
  assert.deepEqual(bySection, { synthetic: 5, posteriordb: 15, applied: 10, bnn: 2, gpu: 3 });
  assert.deepEqual(
    ownMethods(v081Rows.filter((r) => r.suite < 2)).map(({ id, name, mark }) => [id, name, mark]),
    [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]],
  );
  // Thermal audit is recorded for all 7 CPU splits (6/7 PASS, 0 throttle events across all 7).
  const audits = Object.entries(v081.provenance.thermal_audit);
  assert.equal(audits.length, 7);
  assert.equal(audits.filter(([, a]) => a.passed).length, 6);
  assert.ok(audits.every(([, a]) => a.throttle_events === 0));
  assert.equal(v081.provenance.thermal_audit["cpu-4/v08_posteriordb_holdout"].max_temp_spread_c, 4.25);
  // Drawer renders Heat and clock, m0pad 6 cores, and BNN predictions cleanly without full_native.
  const render = viewer(bundle("v0.8.1"));
  const drawerHtml = render("posteriordb", { open: "pdb_garch11" });
  assert.match(drawerHtml, /Heat and clock/);
  assert.match(drawerHtml, /Passed<\/span>: clock speed differed by 0\.43% between samplers/);
  assert.match(drawerHtml, /6 cores, 12 logical CPUs/);
  const bnnHtml = render("bnn");
  assert.match(bnnHtml, /<h2>Predictions<\/h2>/);
  assert.match(bnnHtml, /<h2>Benchmarks from the papers<\/h2>/);
  // Cascade versions companion renames v0.8.0 -> v0.8.0-whitebox and appends v0.8.1-blackbox and v0.8.1.
  const v081Versions = require("../web/data/releases/v0.8.1_cascade_versions.json");
  assert.equal(v081Versions.latest, "v0.8.1");
  const vids = v081Versions.versions.map((v) => v.id);
  assert.ok(vids.includes("v0.8.0-whitebox") && vids.includes("v0.8.1-blackbox") && vids.includes("v0.8.1"));
  assert.equal(vids.at(-1), "v0.8.1");
});

test("v0.8.0 exports all 32 CPU + 3 GPU targets, 9 locked OOD models, BNN predictions, full_native, and cascade versions", () => {
  assert.equal(v080.rev, "v0.8.0");
  assert.equal(v080.provenance.engine.numenomics_git_sha.slice(0, 7), "bcc1771");
  assert.equal(v080.paper_evals.n_targets, 35);
  assert.equal(v080.paper_evals.n_ood_targets, 9);
  assert.equal(v080.paper_evals.n_seeds, 4);
  const v080Rows = benchmarkRows(v080);
  const bySection = Object.fromEntries(
    ["synthetic", "posteriordb", "applied", "bnn", "gpu"].map((s) => [s, v080Rows.filter((r) => sectionOf(r) === s).length]),
  );
  assert.deepEqual(bySection, { synthetic: 5, posteriordb: 15, applied: 10, bnn: 2, gpu: 3 });
  assert.deepEqual(
    ownMethods(v080Rows.filter((r) => r.suite < 2)).map(({ id, name, mark }) => [id, name, mark]),
    [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]],
  );
  // BNN predictive scores are present and render the held-out Predictions section.
  const bnnHtml = viewer(bundle("v0.8.0"))("bnn");
  assert.match(bnnHtml, /<h2>Predictions<\/h2>/);
  assert.match(bnnHtml, /<h2>Benchmarks from the papers<\/h2>/);
  // Full-native zero-C++ 26-model block + radon_varying_slopes showcase.
  assert.equal(v080.full_native.n_models, 26);
  assert.equal(v080.full_native.n_ok, 104);
  assert.equal(v080.full_native.n_cells, 104);
  assert.equal(v080.full_native.radon_varying_slopes_showcase.case_id, "radon_varying_slopes");
  // Cascade versions companion includes v0.7.2-whitebox, v0.8.0-blackbox, and v0.8.0.
  const v080Versions = require("../web/data/releases/v0.8.0_cascade_versions.json");
  assert.equal(v080Versions.latest, "v0.8.0");
  const vids = v080Versions.versions.map((v) => v.id);
  assert.ok(vids.includes("v0.7.2-whitebox") && vids.includes("v0.8.0-blackbox") && vids.includes("v0.8.0"));
  assert.equal(vids.at(-1), "v0.8.0");
});

test("restoreArchive reassembles split atlas cell payloads cleanly", () => {
  const base = JSON.stringify({ atlas: { targets: ["a"], cell_files: ["p1.json"] } });
  const restored = JSON.parse(restoreArchive(base, [JSON.stringify({ a: { m: { ok_count: 2, n: 2 } } })]));
  assert.equal(restored.atlas.cells.a.m.ok_count, 2);
});

const good = { reliability: "ok", bias_ess: 40, wall_s: 5, rungs: "Standard×2" };
const failed = { ...good, status: "ok", reliability: "silent_fail", rungs: "none×2", bias_ess: 100, wall_s: 1 };
const abstained = { ...failed, reliability: "abstain" };
test("iid@n uses the weaker seed for eligibility and shows both passes", () => {
  assert.deepEqual(
    ["Precision", "Standard", "Intermediate", "Exploratory", "none", "Fail"].map(iidSize),
    [1000, 250, 62, 15, 0, 0],
  );
  assert.equal(iidLabel({ rungs: "Precision×2" }), "iid@1000 ×2");
  assert.equal(iidLabel({ rungs: { none: 1, Standard: 1 } }), "iid@250 · Fail");
  assert.equal(iidLabel({ rungs: "none×2" }), "Fail ×2");
  assert.ok(!certified({ ...good, rungs: "none×1+Precision×1" }));
  assert.ok(!certified({ ...good, bias_ess: 2 }));
  assert.ok(!certified({ ...good, rungs: null }));
  assert.ok(certified(good));
});

test("quantiles use measured scores regardless of the diagnostic rung", () => {
  const cells = [good, failed, abstained, { ...good, bias_ess: 60 }];
  const { q1, median, q3, measured } = distribution(cells, "bias_ess");
  assert.deepEqual([q1, median, q3, measured], [50, 60, 80, 3]);
  assert.equal(distribution(cells, "wall_s").median, 5);
  assert.equal(distribution([failed, abstained], "wall_s").median, 1);
  assert.equal(distribution(cells, "bias_ess_per_1k_evals").median, null);
  assert.equal(distribution(cells, "elpd").median, null);
});

test("optima compare actual values and guard only raw wall time", () => {
  const row = {
    methods: {
      good,
      tied: { ...good },
      failed,
      abstained,
      fast: { ...good, rungs: "Exploratory×2", wall_s: 2, bias_ess: 20 },
    },
  };
  assert.deepEqual([...winners(row, "bias_ess")], ["failed"]);
  assert.deepEqual([...winners(row, "wall_s")], ["good", "tied"]);
  assert.equal(winners({ methods: { failed, abstained } }, "bias_ess").size, 1);
  assert.equal(winners(row, "ece").size, 0);
  const tie = { methods: { good, failed: { ...failed, bias_ess: 40 } } };
  assert.deepEqual([...winners(tie, "bias_ess")], ["good", "failed"]);
});

test("real release retains all posterior cells and orders engines by the displayed measure", () => {
  const all = benchmarkRows(v052);
  const cpu = all.filter((t) => t.lane === "cpu-1");
  assert.equal(cpu.length, 20);
  const ids = Object.keys(cpu[0].methods);
  const order = standing(cpu, ids, "bias_ess");
  assert.equal(order[0].id, "numenomics");
  assert.ok(order[0].median > 100);
  assert.notDeepEqual(
    order.map((a) => a.id),
    standing(cpu, ids, "wall_s").map((a) => a.id),
  );
  const bnn = all.filter((t) => t.split === "bnn");
  assert.equal(bnn.length, 6);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).length, 60);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).filter((m) => m.predictive).length, 60);
  assert.equal(bnn[0].methods.numenomics.reliability, "ok");
  assert.equal(all.filter((t) => t.suite === 2).length, 3);
  assert.equal(
    all.some((t) => t.lane === "cpu-4" && t.split === "holdout"),
    true,
  );
});

test("raw apin.run.v1 and GPU uploads preserve engine keys, rates and predictions", () => {
  const method = "numenomics:/content/numenomics/target/release/numenomics-worker";
  for (const id of [method, "numenomics", "numenomics_gpu_t4"]) assert.equal(engineName(id), "Cascade");
  const doc = {
    schema: "apin.run.v1",
    hardware_profile: "cpu-8",
    split: "applied",
    methods: [method],
    case_ids: ["custom_bnn"],
    per_case: {
      custom_bnn: {
        [method]: {
          bias_ess: { bias_ess: 17, worst_group: "rbf" },
          median_wall_s: 2,
          median_evals: 4000,
          rungs: { Standard: 2 },
          reliability: "ok",
          predictive_summary: { elpd: -13, ece: 0.23 },
        },
      },
    },
  };
  assert.ok(isApinRunPayload(doc));
  const m = benchmarkRows(doc)[0].methods.numenomics;
  assert.equal(m.bias_ess_per_s, 8.5);
  assert.equal(m.bias_ess_per_1k_evals, 4.25);
  assert.equal(m.predictive.elpd, -13);
  assert.equal(iidLabel(m), "iid@250 ×2");
  assert.throws(() => benchmarkRows({ ...doc, quarantined_shards: [0] }), /quarantined/);
  const gpu = benchmarkRows({
    schema_version: "v3.2-colab-gpu-t4",
    runs: [
      {
        method: "numenomics_gpu_t4",
        precision: "fp64",
        metrics: { cases: [{ case: "toy_2d", bias_ess: 50, wall_s: 2 }] },
      },
    ],
  });
  assert.equal(gpu[0].methods.numenomics_gpu_t4.bias_ess_per_s, 25);
  assert.equal(gpu[0].methods.numenomics_gpu_t4.precision, "fp64");
});

test("adaptApinRunRecords aggregates repeated seeds and separates hardware profiles", () => {
  const base = {
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "core",
    method: "defensive_is_bridge",
    primary_score: 0.9,
    wall_s_median: 0.5,
    metrics: { target: "eight_schools", dim: 10, max_rhat: 1.004, divs: 0, min_ess: 400 },
  };
  const seed15 = { ...base, id: "r15", seed: 15, primary_score: 0.2 };
  const seed16 = {
    ...base,
    id: "r16",
    seed: 16,
    primary_score: 0.8,
    status: "timeout",
    wall_s_median: 10.0,
    metrics: { target: "eight_schools", dim: 10, status: "timeout", max_rhat: null, divs: null, min_ess: null },
  };
  const gpuRun = {
    ...base,
    id: "r_gpu",
    seed: 15,
    hardware_profile: "gpu-T4",
    wall_s_median: 0.2,
  };

  const adapted = adaptApinRunRecords([seed15, seed16, gpuRun], { rev: "multi-seed-hw" });
  const reversed = adaptApinRunRecords([seed16, seed15, gpuRun], { rev: "multi-seed-hw" });
  assert.equal(adapted.paper_evals.n_targets, 2);
  assert.equal(adapted.paper_evals.n_seeds, 2);

  const cpuTarget = adapted.paper_evals.targets.find((t) => t.suite === "cpu-1/core");
  const gpuTarget = adapted.paper_evals.targets.find((t) => t.suite === "gpu-T4/core");
  assert.ok(cpuTarget, "expected cpu-1/core target");
  assert.ok(gpuTarget, "expected gpu-T4/core target");
  assert.equal(cpuTarget.target, "eight_schools (cpu-1)");
  assert.equal(gpuTarget.target, "eight_schools (gpu-T4)");

  const cpuCell = cpuTarget.methods.defensive_is_bridge;
  const cpuCellRev = reversed.paper_evals.targets.find((t) => t.suite === "cpu-1/core").methods.defensive_is_bridge;
  assert.equal(cpuCell.n, 2);
  assert.equal(cpuCell.ok_count, 1);
  assert.equal(cpuCell.timeout_count, 1);
  assert.equal(cpuCell.status, "incomplete");
  assert.equal(cpuCell.apin.primary_score, 0.5);
  assert.equal(cpuCellRev.apin.primary_score, 0.5);
  assert.deepEqual(cpuCell.seeds.seed, [15, 16]);
  assert.deepEqual(cpuCell.seeds.status, ["ok", "timeout"]);

  const gpuCell = gpuTarget.methods.defensive_is_bridge;
  assert.equal(gpuCell.n, 1);
  assert.equal(gpuCell.time_s, 0.2);
  assert.deepEqual(gpuCell.seeds.seed, [15]);
});

test("Prism SBI & Amortized suite retains all 20 tasks, omits missing measurements, and supports raw uploads", () => {
  assert.equal(v072.prism_sbi_file, "v0.7.2_prism_sbi.json");
  const sbiAll = benchmarkRows({ ...v052, prism_sbi: v052PrismSbi }).filter((r) => r.suite === 3);
  assert.equal(sbiAll.length, 20);
  const sbiOnly = sbiAll.filter((r) => r.track === "sbi");
  const amortOnly = sbiAll.filter((r) => r.track === "amortized");
  assert.equal(sbiOnly.length, 15);
  assert.equal(amortOnly.length, 5);
  assert.equal(sbiOnly.filter((r) => r.split === "dev").length, 8);
  assert.equal(sbiOnly.filter((r) => r.split === "holdout").length, 5);
  assert.equal(sbiOnly.filter((r) => r.split === "frontier").length, 2);
  assert.equal(amortOnly.filter((r) => r.split === "frontier").length, 2);
  assert.equal(engineName("prism"), "Prism");
  assert.equal(engineName("bf_flow_matching"), "BF Flow");
  assert.equal(engineName("sbi_npe_nsf"), "sbi NPE");

  const ids = Object.keys(sbiOnly[0].methods);
  assert.equal(ids.length, 15);
  const order = standing(sbiOnly, ids, "energy_score");
  assert.equal(order[0].id, "prism");
  assert.equal(order[0].measured, 15);
  const amortOrder = standing(amortOnly, Object.keys(amortOnly[0].methods), "energy_score");
  assert.deepEqual(
    amortOrder.filter((r) => r.measured === 5).slice(0, 2).map((r) => r.id).sort(),
    ["bf_coupling_spline_oracle_polished", "prism"],
  );
  assert.equal(amortOrder.find((r) => r.id === "prism").measured, 5);
  // Standing order follows the selected measure
  assert.notDeepEqual(
    order.map((a) => a.id),
    standing(sbiOnly, ids, "infer_ms").map((a) => a.id),
  );
  // Sample-only methods report null log q rather than -Infinity when every cell lacks a closed-form density
  const fmpeLogQ = distribution(
    sbiOnly.map((r) => r.methods.sbi_fmpe),
    "heldout_log_q",
  );
  assert.equal(fmpeLogQ.median, null);
  // Coverage winners choose the completed engine closest to nominal 0.90
  const covWin = winners(
    {
      methods: {
        over: { sbi: true, status: "ok", coverage_90: 0.99 },
        exact: { sbi: true, status: "ok", coverage_90: 0.902 },
        timed_out: { sbi: true, status: "timeout", coverage_90: 0.9 },
      },
    },
    "coverage_90",
  );
  assert.deepEqual([...covWin], ["exact"]);

  // Direct upload of multi-budget and multi-seed prism.sbi_bench.v2 preserves each budget lane and aggregates seeds
  const uploaded = benchmarkRows({
    schema_version: "prism.sbi_bench.v2",
    hardware: { gpu: "NVIDIA GeForce RTX 5090" },
    track_a_sbi: [
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 0,
        n_sim: 1000,
        mean_energy_score: 0.31,
        es_skill: 0.45,
      },
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 1,
        n_sim: 1000,
        mean_energy_score: 0.29,
        es_skill: 0.49,
      },
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 0,
        n_sim: 5000,
        mean_energy_score: 0.21,
        es_skill: 0.62,
      },
    ],
  });
  assert.equal(uploaded.length, 2);
  assert.deepEqual(
    uploaded.map((r) => r.lane),
    ["RTX 5090 · N = 1,000", "RTX 5090 · N = 5,000"],
  );
  assert.equal(uploaded[0].methods.prism.n_seeds, 2);
  assert.ok(Math.abs(uploaded[0].methods.prism.energy_score - 0.3) < 1e-12);
  assert.equal(uploaded[1].methods.prism.energy_score, 0.21);
});

test("PFN & PPD suite retains all 14 paired families, distinguishes ∞ from missing densities, and supports uploads", () => {
  assert.equal(v072.pfn_ppd_file, "v0.7.2_pfn_ppd.json");
  const pfnAll = benchmarkRows({ ...v052, prism_sbi: v052PrismSbi, pfn_ppd: v052PfnPpd }).filter((r) => r.suite === 4);
  assert.equal(pfnAll.length, 14);
  const declared = pfnAll.filter((r) => r.track !== "blind");
  const blind = pfnAll.filter((r) => r.track === "blind");
  assert.equal(declared.length, 10);
  assert.equal(blind.length, 4);
  assert.equal(engineName("NumenomicsPFN"), "PFN v2");
  assert.equal(engineName("NumenomicsPFNAuto"), "PFN Auto");
  assert.equal(engineName("PriorLabsTabPFNV2"), "TabPFN v2");

  const declIds = Object.keys(declared[0].methods);
  assert.equal(declIds.length, 9);
  const order = standing(declared, declIds, "energy_score");
  assert.deepEqual(
    new Set(order.slice(0, 2).map((a) => a.id)),
    new Set(["NumenomicsPFN", "NumenomicsPFNDyadic"]),
  );
  assert.equal(order[0].measured, 10);
  assert.equal(order[1].measured, 10);

  // Analytical Grade-A Bayes Oracle is a reference column and never claims contender winner badges
  const gradeARow = declared.find((r) => r.grade === "A");
  assert.equal(gradeARow.methods.ExactBayesOracle.oracle_ref, true);
  assert.equal(winners(gradeARow, "joint_nll").has("ExactBayesOracle"), false);

  // Sample-only particle methods report null joint_nll median rather than +Infinity
  const hmcJnll = distribution(
    declared.map((r) => r.methods.NumPyHMC),
    "joint_nll",
  );
  assert.equal(hmcJnll.median, null);

  // Duplicate-site latent targets omit ambient densities without turning blind medians infinite
  const autoBlindJnll = distribution(
    blind.map((r) => r.methods.NumenomicsPFNAuto),
    "joint_nll",
  );
  assert.ok(Number.isFinite(autoBlindJnll.median));

  // Direct upload of pfn_ppd.sota.v1 creates suite-4 rows
  const uploadedPfn = benchmarkRows({
    schema_version: "pfn_ppd.sota.v1",
    family_meta: {
      pfn_nig_v1: {
        track: "declared",
        split: "dev",
        grade: "A",
        binary: false,
        latent: false,
        has_decision: false,
        n_context: 48,
        n_queries: 8,
        feature_dim: 4,
      },
    },
    sota_k10_rows: [
      {
        family: "pfn_nig_v1",
        split: "dev",
        grade: "A",
        method: "NumenomicsPFN",
        k: 10,
        failures: 0,
        energy: 0.91,
        joint_nll: 1.42,
        marginal_crps: 0.58,
        cov90: 0.9,
        warm_ms: 0.45,
      },
    ],
    blind_rows: [],
  });
  assert.equal(uploadedPfn.length, 1);
  assert.equal(uploadedPfn[0].suite, 4);
  assert.equal(uploadedPfn[0].methods.NumenomicsPFN.energy_score, 0.91);

  // Both MMM families expose counterfactual decision scores, and infinite excess_nll is preserved
  for (const mmmId of ["pfn_mmm_grid_v1", "pfn_mmm_v1"]) {
    const mmmRow = declared.find((r) => r.target === mmmId);
    assert.equal(mmmRow.has_decision, true);
    assert.equal(mmmRow.methods.NumenomicsPFN.no_decision, false);
    assert.ok(Number.isFinite(mmmRow.methods.NumenomicsPFN.decision_crps));
  }
  const bmaRow = declared.find((r) => r.target === "pfn_bma_v1");
  assert.equal(bmaRow.methods.PriorLabsTabPFNBalanced.joint_nll_infinite, true);
  assert.equal(bmaRow.methods.PriorLabsTabPFNBalanced.excess_nll_infinite, true);

  // Direct upload of apin.pfn_ppd.v1 summaries/rows creates suite-4 rows and infers has_decision
  const uploadedApinPfn = benchmarkRows({
    schema_version: "apin.pfn_ppd.v1",
    reports: [
      {
        method_id: "NumenomicsPFN",
        suite: ["pfn_mmm_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.97,
        joint_nll_per_response: 0.51,
        marginal_crps: 0.24,
        decision_crps: 0.059,
        coverage: { "0.9": 0.9 },
        warm_seconds: 0.02,
      },
      {
        method_id: "DiagonalPFN",
        suite: ["pfn_mmm_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.98,
        joint_nll_per_response: 0.53,
        marginal_crps: 0.25,
        coverage: { "0.9": 0.89 },
        warm_seconds: 0.002,
      },
      {
        method_id: "BalancedCoupling",
        suite: ["pfn_robust_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.85,
        joint_nll_per_response: 1.01,
        marginal_crps: 0.31,
        coverage: { "0.9": 0.91 },
        warm_seconds: 0.003,
      },
      {
        method_id: "PriorLabsTabPFNBalanced",
        suite: ["pfn_bma_v1"],
        grade: "A",
        k: 10,
        failures: 0,
        energy: 5.42,
        infinite_fields: { joint_nll: "+inf", excess_nll: "+inf" },
        marginal_crps: 2.47,
        coverage: { "0.9": 0.275 },
        warm_ms: 307.7,
      },
    ],
  });
  assert.equal(uploadedApinPfn.length, 3);
  assert.equal(uploadedApinPfn[0].has_decision, true);
  assert.deepEqual(Object.keys(uploadedApinPfn[0].methods), ["NumenomicsPFN", "DiagonalPFN"]);
  assert.ok(Math.abs(uploadedApinPfn[0].methods.NumenomicsPFN.infer_ms - 20) < 1e-9);
  assert.deepEqual(Object.keys(uploadedApinPfn[1].methods), ["BalancedCoupling"]);
  assert.equal(uploadedApinPfn[1].methods.BalancedCoupling.energy_score, 0.85);
  assert.equal(uploadedApinPfn[2].methods.PriorLabsTabPFNBalanced.excess_nll_infinite, true);
});

test("Suite 3 optimizes all six measures across both rosters without awarding the control", () => {
  const rows = benchmarkRows({ ...v052, prism_sbi: v052PrismSbi }).filter((r) => r.suite === 3);
  assert.match(engineName("prior_only_control"), /control/i);
  assert.equal(engineName("amortized_npe"), "Ridge Gaussian");
  assert.equal(engineName("amortized_npe_oracle_polished"), "Ridge Gaussian+");
  const loss = {
    energy_score: (v) => v,
    es_skill: (v) => -v,
    heldout_log_q: (v) => -v,
    ref_c2st: (v) => v,
    coverage_90: (v) => Math.abs(v - 0.9),
    infer_ms: (v) => v,
  };
  let noRef = 0;
  for (const row of rows) {
    assert.equal(Object.keys(row.methods).length, row.track === "sbi" ? 15 : 21);
    for (const [key, score] of Object.entries(loss)) {
      const entries = Object.entries(row.methods)
        .filter(([id, m]) => id !== "prior_only_control" && m.status === "ok" && Number.isFinite(m[key]))
        .map(([id, m]) => [id, score(m[key])]);
      const optimum = Math.min(...entries.map(([, v]) => v));
      const expected = new Set(entries.filter(([, v]) => v <= optimum + 1e-12).map(([id]) => id));
      assert.deepEqual(winners(row, key), expected, row.target + " " + key);
      if (!expected.size) {
        assert.equal(key, "ref_c2st");
        noRef++;
      }
    }
  }
  assert.equal(noRef, 9);
  assert.deepEqual(winners({ methods: { prior_only_control: rows[0].methods.prior_only_control } }, "infer_ms"), new Set());
});

test("C2ST medians omit unmeasured and inapplicable cells", () => {
  const rows = benchmarkRows({ ...v052, prism_sbi: v052PrismSbi }).filter((r) => r.suite === 3);
  const cell = (target, id) => rows.find((r) => r.target === target).methods[id];
  const missing = cell("ddm_varn", "prism");
  const valid = cell("two_moons", "prism");
  const skipped = { ...valid, status: "skipped", ref_c2st: null };
  const timeout = { ...valid, status: "timeout" };
  assert.equal(skipped.status, "skipped");
  assert.equal(distribution([missing], "ref_c2st").median, null);
  assert.equal(distribution([valid, missing], "ref_c2st").median, valid.ref_c2st);
  assert.equal(distribution([skipped], "ref_c2st").median, null);
  assert.equal(distribution([timeout], "ref_c2st").median, null);
  assert.equal(distribution([valid, missing, timeout], "ref_c2st").median, valid.ref_c2st);
  assert.equal(distribution([timeout], "heldout_log_q").median, null);
  assert.equal(distribution([cell("amortized_slcp_5d", "prism")], "heldout_log_q").median, null);
});

test("Lighthouse Frontier preserves track, budgets and protocol metadata through upload", () => {
  const task = { family_id: "new", method_id: "prism", status_kind: "timeout", split: "frontier" };
  const upload = {
    schema_version: "prism.lighthouse.v1",
    n_sim: 12000,
    timeout_policy: { mode: "unconstrained" },
    oracle_polisher: "adaptive",
    tiers: ["frontier"],
    lighthouse: {
      track_a_sbi: [task],
      track_c_amortized: [{ ...task, family_id: "oracle", n_sim: 24000 }],
    },
  };
  const rows = benchmarkRows(upload);
  assert.deepEqual(rows.map(({ split, track, protocol }) => [split, track, protocol.n_sim]), [
    ["frontier", "sbi", 12000],
    ["frontier", "amortized", 24000],
  ]);
  assert.equal(rows[0].methods.prism.status, "timeout");
  for (const k of ["timeout_policy", "oracle_polisher", "tiers"])
    assert.deepEqual(rows[1].protocol[k], upload[k]);
});

test("a downloaded schema-3 bundle contains all companions and reopens without any reader", async () => {
  const sampleVersions = {
    schema: 1,
    latest: "v0.7.2",
    comparator: "nutpie",
    versions: [{ id: "v0.2.0", label: "v0.2.0" }, { id: "v0.7.2", label: "v0.7.2" }],
    targets: [],
  };
  const withVersions = { ...v072, cascade_versions_file: "v0.7.2_cascade_versions.json" };
  const sources = new Map([
    [v072.prism_sbi_file, v072PrismSbi],
    [v072.pfn_ppd_file, v072PfnPpd],
    ["v0.7.2_cascade_versions.json", sampleVersions],
  ]);
  const requests = [];
  const published = await readRelease(JSON.stringify(withVersions), async (name) => {
    requests.push(name);
    return JSON.stringify(sources.get(name));
  });
  assert.deepEqual(requests.sort(), [...sources.keys()].sort());
  const text = serializeBundle(published);
  const local = await readRelease(text, () => assert.fail("A bundle must never request companions"));
  assert.equal(local.schema, 3);
  assert.equal(local.rev, published.rev);
  assert.deepEqual(local.prism_sbi, v052PrismSbi);
  assert.deepEqual(local.pfn_ppd, v052PfnPpd);
  assert.deepEqual(local.cascade_versions, sampleVersions);
  assert.ok(!("prism_sbi_file" in local) && !("pfn_ppd_file" in local) && !("cascade_versions_file" in local));
  assert.equal(published.prism_sbi_file, v052.prism_sbi_file);
  const rows = benchmarkRows(local);
  assert.deepEqual(rows, benchmarkRows(published));
  assert.deepEqual([0, 1, 2, 3, 4].map((suite) => rows.filter((r) => r.suite === suite).length), [40, 17, 3, 20, 14]);
});

test("inline companions take precedence over filenames and local files never resolve relative URLs", async () => {
  const v072Versions = require("../web/data/releases/v0.7.2_cascade_versions.json");
  assert.equal(v072Versions.versions.length, 22);
  assert.deepEqual(
    v072Versions.versions.map((v) => v.id),
    [
      "v0.2.0", "v0.3.0", "v0.5.0", "v0.5.1", "v0.5.2-pre", "v0.5.2",
      "162-wbpce", "163-rnc", "164-pura", "165-etgess", "166-wb-cascade",
      "v0.5.3", "v0.6.0-blackbox", "v0.6.0-whitebox", "v0.6.2-blackbox",
      "v0.6.2-whitebox", "v0.7.0-blackbox", "v0.7.0-whitebox", "v0.7.1-blackbox",
      "v0.7.1-whitebox", "v0.7.2-blackbox", "v0.7.2",
    ],
  );
  const hybrid = { ...v072, pfn_ppd: v072PfnPpd };
  const names = [];
  const data = await readRelease(JSON.stringify(hybrid), (name) => {
    names.push(name);
    return JSON.stringify(name === v072.prism_sbi_file ? v072PrismSbi : v072Versions);
  });
  assert.deepEqual(names.sort(), [v052.cascade_versions_file, v052.prism_sbi_file].sort());
  await readRelease(JSON.stringify(data), () => assert.fail("Already inline"));
  const local = await readRelease(JSON.stringify(hybrid));
  assert.equal(local.prism_sbi, undefined);
  assert.equal(local.cascade_versions, undefined);
  assert.equal(benchmarkRows(local).filter((r) => r.suite === 4).length, 14);
});

test("lane selection follows the measured CPU profiles, applied source and GPU hardware", () => {
  const extra = {
    ...v052,
    provenance: { ...v052.provenance, sources: [{ suite: "cpu-8/applied" }] },
    paper_evals: {
      ...v052.paper_evals,
      targets: [...v052.paper_evals.targets, { ...v052.paper_evals.targets[0], suite: "cpu-8/dev" }],
    },
  };
  const rows = benchmarkRows(extra);
  assert.deepEqual(lanesFor(rows, 0), ["cpu-1", "cpu-4", "cpu-8"]);
  assert.deepEqual(lanesFor(rows, 1), ["cpu-8"]);
  assert.deepEqual(lanesFor(rows, 2), ["gpu-T4"]);
  assert.equal(laneName("cpu-4", extra), "cpu-4");
  assert.equal(laneName("gpu-T4", extra), "RTX 5090");
  assert.equal(laneName("gpu-T4", { provenance: { host: { gpu_model: "NVIDIA GeForce RTX 5090" } } }), "RTX 5090");
  assert.equal(laneName("gpu-T4", { gpu: { nvidia_smi: "Tesla T4, 15360 MiB" } }), "Tesla T4");
  assert.equal(laneName("gpu-X"), "gpu-X");
  const budget = v052.provenance.budget["cpu-1"];
  assert.equal(peerRule(budget), "Default schedules");
  assert.equal(peerRule({ ...budget, max_evaluations: 100000, peer_max_evals: 0 }), "Package-default peers");
  assert.equal(peerRule({ ...budget, max_evaluations: 100000, peer_max_evals: 100000 }), "Peer cap unverified");
  assert.equal(peerRule({}), "Peer budget unreported");
});

test("measured seed diagnostics reach the CPU inspector, including a recorded zero divergence count", () => {
  const target = v052.paper_evals.targets[0];
  const base = target.methods.numenomics;
  const unmeasuredBase = { ...base, gate: null, max_rhat: null, divs: null, seeds: { status: ["ok", "ok"], time_s: [1, 1], max_rhat: [null, null], divs: [null, null] } };
  const cell = {
    ...base,
    gate: null,
    min_ess: 120,
    max_rhat: null,
    divs: null,
    apin: { ...base.apin, evals: null, bias_ess: 120 },
    seeds: { status: ["ok", "ok"], time_s: [1, 1], evals: [1000, 3000], max_rhat: [1, 1.01], divs: [0, 0] },
  };
  const cells = [cell, { ...cell, seeds: { ...cell.seeds, divs: [0, 2] } }, unmeasuredBase];
  const rows = benchmarkRows({
    ...v052, friends: undefined,
    paper_evals: {
      targets: cells.map((numenomics, i) => ({
        target: "case_" + i, suite: "cpu-4/dev", methods: { numenomics },
      })),
    },
  });
  const [good, failed, unmeasured] = rows.map((r) => r.methods.numenomics);
  assert.equal(good.evals, 2000);
  assert.equal(good.bias_ess_per_1k_evals, 60);
  assert.equal(good.max_rhat, 1.005);
  assert.equal(good.divs, 0);
  assert.equal(good.gate, true);
  assert.equal(failed.gate, false);
  assert.equal(unmeasured.gate, null);
  const stats = reportStats(reportGroups(rows)[0]);
  assert.equal(stats.measured, 2);
  assert.equal(stats.converged, 1);
});

test("the release report keeps applied reliability, run completion and GPU outcomes distinct", () => {
  const groups = reportGroups(benchmarkRows({ ...v052, prism_sbi: v052PrismSbi, pfn_ppd: v052PfnPpd }));
  assert.equal(groups.filter((g) => g.suite === 0).length, 6);
  assert.equal(groups.filter((g) => g.suite === 1).length, 2);
  assert.equal(groups.filter((g) => g.suite === 2).length, 1);
  assert.equal(groups.filter((g) => g.suite === 3).length, 2);
  assert.equal(groups.filter((g) => g.suite === 4).length, 2);
  const sample = ["ok", "timeout", "error", "skipped"].map((status) => ({
    methods: { prism: { sbi: true, status, reliability: status === "skipped" ? "abstain" : status } },
  }));
  const { ok, total } = reportStats({ suite: 3, targets: sample });
  assert.deepEqual([ok, total], [1, 3]);
});

test("Prism preserves backend, hardware, training, inference and total wall time at 1,000 observations", () => {
  const first = {
    family_id: "amortized_test", method_id: "prism", seed: 1, status: "ok", backend: "rust_ffi",
    hardware_used: "cuda", train_wall_s: 30, batch_infer_ms_per_obs: 5, total_wall_k1000_s: 35,
  };
  const [row] = benchmarkRows({
    schema_version: "prism.sbi_bench.v2",
    track_c_amortized: [
      first,
      { ...first, seed: 2, total_wall_k1000_s: 37 },
      { ...first, method_id: "other", backend: "python", hardware_used: "cpu", total_wall_k1000_s: 49 },
    ],
  });
  assert.equal(row.split, "dev");
  assert.equal(row.track, "amortized");
  assert.equal(row.methods.prism.backend, "rust_ffi");
  assert.equal(row.methods.prism.hardware_used, "cuda");
  assert.equal(row.methods.prism.train_s, 30);
  assert.equal(row.methods.prism.infer_ms, 5);
  assert.equal(row.methods.prism.total_wall_k1000_s, 36);
  assert.deepEqual([...winners(row, "total_wall_k1000_s")], ["prism"]);
  assert.equal(row.methods.other.backend, "python");
  assert.equal(row.methods.other.hardware_used, "cpu");
  const [exported] = benchmarkRows({
    provenance: { schema_version: "prism.lighthouse.v1" },
    targets: [{ target: "test", split: "dev", methods: { prism: { status: "ok", k1000_s: 34.5 } } }],
  });
  assert.equal(exported.methods.prism.total_wall_k1000_s, 34.5);
});

test("paired PFN differences use the matching native TabPFN interval and distinguish zero from missing", () => {
  const [first, second, third, fourth, fifth] = v052PfnPpd.targets;
  const blind = v052PfnPpd.targets.find((t) => t.track === "blind");
  const pair = (target, mean_diff, ci95_low, ci95_high) => ({
    family: target.target, hero: target.track === "blind" ? "NumenomicsPFNAuto" : "NumenomicsPFN",
    comparator: "PriorLabsTabPFNV2", k: target.k, energy: { mean_diff, ci95_low, ci95_high },
  });
  const rows = benchmarkRows({
    ...v052PfnPpd, targets: [first, second, third, fourth, fifth, blind],
    paired_intervals: {
      declared_k10_vs_numenomics_pfn: [
        { ...pair(first, 3, 1, 4), comparator: "PriorLabsTabPFNBalanced" },
        { ...pair(first, 3, 1, 4), k: 25 },
        pair(first, -0.30256, -0.5571, -0.11478),
        pair(second, -0.1, -0.3, 0), pair(third, 0.1, -0.2, 0.2), pair(fourth, 0.1, 0.05, 0.2),
      ],
      blind_vs_numenomics_pfn_auto: [pair(blind, -0.01144, -0.03136, 0.01101)],
    },
  });
  assert.deepEqual(rows.map((r) => r.paired.outcome), ["win", "overlap", "overlap", "loss", "estimate", "overlap"]);
  assert.equal(rows[0].paired.mean, -0.30256);
  assert.equal(rows[4].paired.low, null);
  assert.equal(rows[4].paired.high, null);
  assert.equal(rows[5].paired.mean, -0.01144);
});

test("every published bake-off resolves its own files and retains measured diagnostics after bundling", async () => {
  const read = (file) => readFileSync(join(__dirname, "../web/data/releases", file), "utf8");
  for (const { rev } of manifest.releases) {
    const source = read(rev + ".json");
    if (JSON.parse(source).source_format !== "apin_sota_bakeoff") continue;
    const published = await readRelease(source, read);
    const local = await readRelease(serializeBundle(published), () => assert.fail(rev));
    const rows = benchmarkRows(local);
    assert.deepEqual(rows, benchmarkRows(published));
    assert.deepEqual(lanesFor(rows, 0), [...new Set(published.paper_evals.suites
      .filter((name) => /^cpu-\d+\//.test(name)).map((name) => name.split("/")[0]))]
      .sort((a, b) => a.localeCompare(b, "en", { numeric: true })));
    if (local.prism_sbi) assert.equal(rows.filter((r) => r.suite === 3).length, local.prism_sbi.targets.length);
    if (local.pfn_ppd) assert.equal(rows.filter((r) => r.suite === 4).length, local.pfn_ppd.targets.length);
    if (local.pfn_ppd?.paired_intervals) {
      for (const pair of Object.values(local.pfn_ppd.paired_intervals).flat()) {
        if (pair.comparator !== "PriorLabsTabPFNV2" || !Number.isFinite(pair.energy?.ci95_low)) continue;
        const row = rows.find((r) => r.suite === 4 && r.target === pair.family);
        assert.equal(row.paired.low, pair.energy.ci95_low);
        assert.equal(row.paired.high, pair.energy.ci95_high);
      }
    }
  }
});

test("local apin.run.v1 case summaries use recorded diagnostic medians or seed arrays", () => {
  const [row] = benchmarkRows({
    schema: "apin.run.v1", hardware_profile: "cpu-4", split: "dev",
    per_case: { test: {
      numenomics: { median_max_rhat: 1.01, median_divs: 0 },
      nutpie: { seed_max_rhat: [1, 1.04], seed_divs: [0, 0] },
      pathfinder: { seed_divs: [0, 0] },
    } },
  });
  assert.equal(row.methods.numenomics.gate, true);
  assert.equal(row.methods.nutpie.max_rhat, 1.02);
  assert.equal(row.methods.nutpie.gate, false);
  assert.equal(row.methods.pathfinder.gate, null);
});

// Run the actual renderers without starting a browser or loading a published release.
// The scripts of the page, loaded without a release.
function viewerContext(data, dataset) {
  const elements = {};
  const getElementById = (id) => elements[id] ??= {
    dataset: {}, clientWidth: 1200, setAttribute() {}, querySelector() { return null; },
  };
  const ctx = {
    EvalResults: require("../web/results.js"), data, dataset,
    document: { documentElement: { dataset: {} }, getElementById },
    matchMedia: () => ({ matches: false }),
    ResizeObserver: class { observe() {} },
    fetch: () => new Promise(() => {}),
  };
  for (const file of ["charts.js", "source.js", "app.js"])
    runInNewContext(readFileSync(join(__dirname, "../web", file), "utf8"), ctx, { filename: file });
  return ctx;
}
function viewer(data, dataset = benchmarkRows(data)) {
  const ctx = viewerContext(data, dataset);
  // Render one tab. The chosen state is any subset of the page state.
  return runInNewContext(`
    current = { data };
    rows = dataset;
    (tab = "overview", chosen = {}) => {
      s = { ...state(), tab, ...chosen };
      render();
      return $("main").innerHTML;
    }
  `, ctx);
}

test("peer budgets require enforced caps on every peer and matching clocks", () => {
  const bCurrent = v052.provenance.budget["cpu-4"];
  const rows = benchmarkRows(v052).filter((r) => r.lane === "cpu-4");
  assert.equal(peerRule(bCurrent, rows), "Default schedules");
  const bCapped = { ...bCurrent, max_evaluations: 200000, max_seconds: 60, peer_max_evals: 200000, peer_timeout_seconds: 60 };
  const cappedRelease = { ...v052, provenance: { ...v052.provenance, budget: { ...v052.provenance.budget, "cpu-4": bCapped } } };
  assert.equal(peerRule(bCapped, rows), "Peer cap not universal");
  assert.match(viewer(cappedRelease)(), /Peer cap not universal.*configured cap of 200,000 evals/);
  const metered = { evals_source: "meter", evals: 500, seeds: { evals: [400, 600] } };
  const only = [{ methods: { nutpie: metered, walnutpie: metered } }];
  assert.equal(peerRule(bCapped, only), "Equal-budget peers");
  assert.equal(peerRule(bCapped, [{ methods: { nutpie: { ...metered, seeds: undefined } } }]), "Peer cap unverified");
  assert.equal(peerRule({ ...bCapped, peer_timeout_seconds: 300 }, only), "Metered peers");
  assert.equal(peerRule({ ...bCapped, peer_max_evals: 1000 }, only), "Metered peers");
  assert.equal(peerRule({ ...bCapped, peer_max_evals: 500, max_evaluations: 500 }, only), "Peer cap not universal");
  for (const id of ["cmdstan_diag_e", "cmdstan_dense_e", "numpyro", "blackjax_nuts", "blackjax_smc", "pathfinder"])
    assert.equal(peerRule(bCapped, [...only, { methods: { [id]: metered } }]), "Peer cap not universal");
  assert.equal(
    peerRule({ max_evaluations: 0, max_seconds: 0, peer_max_evals: 0, peer_timeout_seconds: 0 }, rows),
    "Default schedules",
  );
  assert.equal(peerRule({ peer_max_evals: 0 }, rows), "Package-default peers");
  assert.equal(
    peerRule({ max_evaluations: 200000, max_seconds: 60, peer_max_evals: 0, peer_timeout_seconds: 300 }, rows),
    "Package-default peers",
  );
});

test("4x1000 default draw schedule scales iid ladder, local status counts, and missing predictive ties", () => {
  assert.deepEqual(iidSizesFor(4000), {
    Precision: 4000,
    Standard: 1000,
    Intermediate: 250,
    Exploratory: 62,
    none: 0,
    Fail: 0,
  });
  const local4k = benchmarkRows({
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "dev",
    n_draws: 4000,
    per_case: {
      exact_bimodal_2d: {
        numenomics: {
          status: { ok: 4 },
          reliability: "ok",
          rungs: { Standard: 3, Precision: 1 },
          bias_ess: { bias_ess: 1850 },
          median_wall_s: 0.4,
        },
        nutpie: {
          status: { ok: 3, timeout: 1 },
          reliability: "silent_fail",
          rungs: { Standard: 3, none: 1 },
          bias_ess: { bias_ess: 400 },
          median_wall_s: 0.5,
        },
      },
    },
  });
  assert.equal(iidLabel(local4k[0].methods.numenomics), "iid@4000 · iid@1000 ×3");
  assert.equal(certified(local4k[0].methods.numenomics), true);
  assert.equal(outcome(local4k[0].methods.nutpie), "incomplete");
  assert.equal(local4k[0].methods.nutpie.status.length, 4);
  const st = reportStats({ suite: 0, targets: local4k });
  assert.equal(st.ok, 4);
  assert.equal(st.total, 4);
  assert.equal(st.met, 1);
  const html4k = viewer(v052, local4k)("synthetic", { open: "exact_bimodal_2d" });
  assert.match(html4k, /4,000, 1,000, 250, 62/);

  // Predictive standing tie-breaker stays deterministic when two engines lack measurements
  const tiedRows = [{ suite: 1, split: "bnn", methods: { a: { ...failed }, b: { ...failed } } }];
  const orderElpd = standing(tiedRows, ["a", "b"], "elpd");
  assert.deepEqual(orderElpd.map((x) => x.id), ["a", "b"]);
  const orderNll = standing(tiedRows, ["a", "b"], "mean_nll");
  assert.deepEqual(orderNll.map((x) => x.id), ["a", "b"]);
});

test("legacy incomplete runs have one muted note and no runtime badges", () => {
  const rows = ["ok", "timeout", "crash", "invalid", "abstain"].map((status) => ({
    target: status, suite: 0, lane: "cpu-4", split: "dev",
    methods: { numenomics: { ...failed, status, seeds: { status: [status] } } },
  }));
  const render = viewer(v052, rows);
  const page = render("synthetic", { open: "timeout" });
  assert.match(page, /Incomplete \(legacy\)/);
  assert.doesNotMatch(page + render(), /⏱|execution errors|abstentions/);
  assert.equal(reportStats({ suite: 0, targets: rows }).score, 100);
});

test("GPU releases keep measured scores below the diagnostic threshold", () => {
  const cases = [
    [v052, 999.493904301306, 386.96769671416223, [false, true, true], [["numenomics_gpu_t4"], ["numenomics_gpu_t4"], ["numenomics_gpu_t4"]], [[], ["numenomics_gpu_t4"], ["numenomics_gpu_t4"]]],
  ];
  for (const [data, cascadeMedian, peerMedian, heroCert, bessWinners, wallWinners] of cases) {
    const rows = benchmarkRows(data).filter((r) => r.suite === 2);
    const hero = "numenomics_gpu_t4", peer = "blackjax_nuts_t4";
    assert.deepEqual(rows.map((r) => certified(r.methods[hero])), heroCert);
    assert.deepEqual(rows.map((r) => certified(r.methods[peer])), [false, true, false]);
    const ranked = standing(rows, [peer, hero], "bias_ess");
    assert.deepEqual(ranked.map((a) => [a.id, a.median, a.measured]), [[hero, cascadeMedian, 3], [peer, peerMedian, 3]]);
    assert.deepEqual(rows.map((r) => [...winners(r, "bias_ess")]), bessWinners);
    assert.deepEqual(rows.map((r) => [...winners(r, "wall_s")]), wallWinners);
    const m = rows[1].methods[peer];
    for (const override of [{ ok: "1/2" }, { ok: "0/0" }, { s_exploratory: 0 }, { bias_ess: 2 },
      { seeds: { status: ["ok", "timeout"] } }]) assert.equal(certified({ ...m, ...override }), false);
    assert.equal(certified({ ...m, ok: undefined, s_exploratory: undefined }), true);
    assert.equal(reportStats({ suite: 2, targets: rows }).score, cascadeMedian);
  }
  const [local] = benchmarkRows({
    schema_version: "v3.2-colab-gpu-t4",
    runs: [{ method: "test", metrics: { cases: [{ case: "test", ok: "2/2", bias_ess: 3 }] } }],
  });
  assert.ok(certified(local.methods.test));
});

const predKeys = ["elpd", "mean_nll", "brier", "ece", "accuracy"];
test("held-out scores use complete predictions even when all posterior cells fail", () => {
  const rows = benchmarkRows(v052).filter((r) => r.split === "bnn");
  const cells = rows.map((r) => r.methods.numenomics);
  assert.ok(distribution(cells, "bias_ess").median > 10);
  for (const k of predKeys) {
    const stats = distribution(cells, k);
    assert.equal(stats.measured, k === "brier" || k === "accuracy" ? 3 : 6);
    assert.ok(Number.isFinite(stats.median));
  }
  // Force every posterior cell below the Bias-ESS diagnostic floor and verify held-out predictions remain intact
  const failedPosteriorRows = rows.map((r) => ({
    ...r,
    methods: Object.fromEntries(
      Object.entries(r.methods).map(([id, m]) => [id, { ...m, bias_ess: 0.3, reliability: "silent_fail" }]),
    ),
  }));
  const render = viewer(v052, failedPosteriorRows);
  for (const k of predKeys) {
    const section = render("bnn", { prediction: k }).split("<h2>Predictions</h2>")[1].split("</section>")[0];
    const rowCells = [...section.matchAll(/<tr><th scope="row">.*?<\/tr>/gs)].map(([row]) => [...row.matchAll(/<td /g)].length);
    assert.deepEqual(rowCells, [10, 10, 10, 10, 10, 10]);
    if (k !== "brier" && k !== "accuracy") assert.doesNotMatch(section, /N\/A|>–</);
  }
  assert.match(render("bnn", { prediction: "accuracy" }), />97\.5</);
});

test("a measured legacy prediction survives a missing posterior, while absent scores stay missing", () => {
  const baseRow = benchmarkRows(v052).find((r) => r.target === "friends_breast_cancer_bnn");
  const partial = {
    ...baseRow.methods.cmdstan_dense_e,
    status: "incomplete",
    seeds: { ...baseRow.methods.cmdstan_dense_e.seeds, status: ["timeout", "ok"] },
  };
  const row = { ...baseRow, methods: { ...baseRow.methods, cmdstan_dense_e: partial } };
  assert.ok(Number.isFinite(partial.predictive.elpd));
  assert.equal(outcome(partial, "elpd"), "ok");
  assert.equal(outcome(partial, "bias_ess"), "incomplete");
  const pred = { ...failed, predictive: row.methods.numenomics.predictive };
  for (const k of predKeys) {
    assert.equal(distribution([partial], k).median, partial.predictive[k]);
    const invalid = [{ ...pred, status: "crash" }, { ...pred, reliability: "abstain" },
      { ...pred, predictive: { ...pred.predictive, [k]: NaN } }];
    assert.equal(distribution(invalid, k).median, null);
    assert.deepEqual([...winners({ methods: { ...invalid, pred } }, k)], ["pred"]);
  }
  const html = viewer(v052, [row])("bnn", { prediction: "elpd", open: row.target });
  assert.match(html, /CmdStan dense <small class="aside">Incomplete \(legacy\)/);
  assert.match(html, /title="Incomplete \(legacy\)">−10\.5</);
});

test("Paper 18 pairs seed diagnostics with their own accuracy and uses both Wilson denominators", () => {
  const seeds = {
    diag_clean: [true, false, null, true, true, true, false, true],
    rung: ["none", "none", "none", "Standard", "Exploratory", "Precision", "Standard", "Standard"],
    bias_ess: [10, 2, 1, 2, 3, 5, 1, 10],
  };
  const h = diagnosticHealth([{ seeds }]);
  assert.deepEqual([h.runs, h.warnings, h.clean, h.unwarned], [8, 2, 5, 2]);
  assert.equal(h.all.rate, 0.25);
  assert.equal(h.amongClean.rate, 0.4);
  assert.ok(Math.abs(h.all.low - 0.07148) < 0.0001);
  assert.ok(Math.abs(h.amongClean.high - 0.76928) < 0.0001);
  assert.equal(wilson(0, 0), null);
  assert.equal(diagnosticHealth([{ seeds: { diag_clean: [null] } }]).amongClean, null);
  assert.equal(diagnosticHealth([failed]).runs, 0);
});

test("paired risks, debiased scores and timing survive upload, rendering and ranking", () => {
  const agg = {
    status: { ok: 2 }, rungs: { none: 1, Precision: 1 }, seed_rung: ["none", "Precision"],
    seed_diag_clean: [true, false], seed_pareto_k: [0.2, 0.7], seed_kish_ess: [77, 5],
    median_compile_s: 2, median_jit_s: 1.5, median_warmup_s: 3, median_sampling_s: 1,
    median_warmup_evals: 800, median_sampling_evals: 200, median_evals: 1000, median_wall_s: 4,
    bias_ess: { bias_ess: 1.8, debiased_bias_ess: 19, mean_std_risk: -0.003, worst_bias_share: 0.34 },
    paired_risk_vs_numenomics: { mean_diff: -0.034, ci95_low: -0.05, ci95_high: -0.018, n_blocks: 2 },
  };
  const rows = benchmarkRows({ schema: "apin.run.v1", hardware_profile: "cpu-4", split: "dev",
    per_case: { test: { nutpie: agg } } });
  const peer = rows[0].methods.nutpie;
  assert.equal(peer.paired_risk.mean_diff, -0.034);
  for (const key of ["bias_ess", "debiased_bias_ess", "mean_std_risk", "bias_ess_per_s", "bias_ess_per_1k_evals"]) {
    assert.equal(distribution([peer], key).median, peer[key]);
    assert.deepEqual([...winners(rows[0], key)], ["nutpie"]);
  }
  assert.equal(winners(rows[0], "wall_s").size, 0);
  const html = viewer(v052, rows)("synthetic", { open: "test" });
  for (const text of ["Debiased Bias-ESS", "Paired differences in risk", "95% interval", "−0.0500 to −0.0180",
    "1/2", "still inaccurate", "95% Wilson", "Pareto k̂", "Kish ESS",
    "Compile", "JIT", "Warmup", "Sampling", "800", "200"]) assert.ok(html.includes(text), text);
  const release = benchmarkRows({ schema: 3, source_format: "apin_sota_bakeoff", paper_evals: { targets: [
    { target: "test", suite: "cpu-4/dev", methods: { nutpie: { apin: peer, seeds: { ...peer.seeds, status: ["ok", "ok"] } } } },
  ] } });
  assert.equal(diagnosticHealth([release[0].methods.nutpie]).unwarned, 1);
});

test("a contrast against another release's Cascade is not shown", () => {
  const row = (own) => ({ methods: {
    numenomics: { mean_std_risk: own }, nutpie: { mean_std_risk: 0.02, paired_risk: { mean_diff: -0.019 } } } });
  assert.equal(pairedRisk(row(0.001), "nutpie").mean_diff, -0.019);
  assert.equal(pairedRisk(row(0.002), "nutpie"), null);
  assert.equal(pairedRisk(row(0.001), "numenomics"), null);
  // Every contrast in v0.5.3 was computed against its own Cascade. The peers in
  // v0.6.0 were carried over from v0.5.3, together with their old contrasts.
  const kept = (rev) => benchmarkRows(require(`../web/data/releases/${rev}.json`)).filter((r) => r.suite < 2)
    .flatMap((r) => Object.keys(r.methods).filter((id) => pairedRisk(r, id))).length;
  assert.ok(kept("v0.5.3") > 250);
  assert.equal(kept("v0.6.0"), 0);
});

test("own methods are labelled by their recorded access contract", () => {
  const marks = (rows) => ownMethods(rows).map(({ id, name, mark }) => [id, name, mark]);
  const cpu = (rev) => benchmarkRows(require(`../web/data/releases/${rev}.json`)).filter((r) => r.suite < 2);
  assert.deepEqual(marks(cpu("v0.7.2")), [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]]);
  assert.deepEqual(marks(cpu("v0.7.1")), [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]]);
  assert.deepEqual(marks(cpu("v0.7.0")), [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]]);
  assert.deepEqual(marks(cpu("v0.6.2")), [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]]);
  assert.deepEqual(marks(cpu("v0.5.2")), [["numenomics", "Cascade", "own"]]);
  const agg = { status: { ok: 1 }, bias_ess: 100, median_wall_s: 1 };
  const uploaded = benchmarkRows({ schema: "apin.run.v1", hardware_profile: "cpu-4", split: "applied_v06", per_case: {
    friends_hmm_regime: { "numenomics_blackbox:/tmp/worker": agg, "numenomics_whitebox:/tmp/worker": agg } } });
  assert.deepEqual(marks(uploaded), [["numenomics", "White-box", "white"], ["cascade_v06_blackbox", "Black-box", "black"]]);
  assert.equal(sectionOf(uploaded[0]), "applied");
  assert.equal(uploaded[0].dim, 42);
});

test("an unrecorded diagnostic is neither a pass nor a failure", () => {
  const rows = benchmarkRows(v052).filter((r) => r.suite < 2);
  assert.deepEqual(cleanRuns(rows.map((r) => r.methods.pathfinder)), { k: 0, n: 0 });
  assert.ok(cleanRuns(rows.map((r) => r.methods.nutpie)).n > 300);
  const diagnostics = viewer(v052)().split("<h2>Diagnostics</h2>")[1];
  assert.match(diagnostics, /title="Not recorded">–/);
});

test("ordinary ESS appears only when the run recorded it", () => {
  const upload = (extra) => benchmarkRows({ schema: "apin.run.v1", hardware_profile: "cpu-4", split: "dev",
    per_case: { test: { nutpie: { status: { ok: 1 }, bias_ess: 100, median_wall_s: 2, ...extra } } } });
  const shown = (rows, chosen) => viewer(v052, rows)("synthetic", { open: "test", ...chosen });
  assert.doesNotMatch(shown(upload({})), /ESS from the chains/);
  assert.match(shown(upload({ median_min_ess_bulk: 640 })), />640<[\s\S]*ESS from the chains/);
  assert.match(shown(upload({ median_min_ess_bulk: 640 }), { ess: "bias_ess_per_s" }), />320</);
  // v0.6.2 did not record ordinary ESS; v0.7.2 records it on Cascade and freshly-run textbook/BNN peers.
  const v062Archived = require("../web/data/releases/v0.6.2.json");
  for (const tab of ["synthetic", "posteriordb", "applied", "bnn"])
    assert.doesNotMatch(viewer(v062Archived)(tab, { open: "exact_bimodal_2d" }), /ESS from the chains/);
  assert.match(viewer(v072)("synthetic", { open: "exact_bimodal_2d" }), /ESS from the chains/);
});

const bundle = (rev) => {
  const data = { ...require(`../web/data/releases/${rev}.json`) };
  for (const key of ["prism_sbi", "pfn_ppd", "cascade_versions", "reactive_retry"])
    if (data[key + "_file"]) data[key] = require(`../web/data/releases/${data[key + "_file"]}`);
  return data;
};
test("every tab of every release renders the same controls first and no broken value", () => {
  for (const { rev } of manifest.releases) {
    const render = viewer(bundle(rev));
    for (const tab of ["overview", "synthetic", "posteriordb", "applied", "bnn", "gpu", "simulation", "versions"]) {
      const html = render(tab);
      // The page says "holdout" only in the provenance badge and in the count of private holdout models.
      assert.doesNotMatch(html.replace(/Private holdout \(sealed\)|private holdout models?/g, "").replace(/<[^>]+>/g, " "), /NaN|undefined|\[object|Infinity|\b(holdout|dev|val)\b/, `${rev} ${tab}`);
      assert.match(html, /^<nav class="tabs"[\s\S]*?<\/nav><div class="controls">[\s\S]*?<h2>Results<\/h2>/);
      assert.match(html, /<h2>Diagnostics<\/h2>/);
      assert.equal(html.split("</nav>")[0].match(/<button/g).length, 8);
    }
    for (const track of ["sbi|RTX 5090 · N = 2,000", "amortized|RTX 5090 · N = 2,000"])
      assert.match(render("simulation", { study: "3|" + track }), /Energy skill/);
    for (const track of ["declared", "blind"])
      assert.match(render("simulation", { study: `4|${track}|NVIDIA GeForce RTX 5090 · paired` }), /Difference from TabPFN v2/);
  }
});

test("a tab without the chosen lane falls back and keeps the choice", () => {
  const render = viewer(bundle("v0.7.2"));
  const pressed = (html) => [...html.matchAll(/data-scope="([^"]+)" aria-pressed="true"/g)].map((m) => m[1]);
  assert.deepEqual(pressed(render("synthetic", { lane: "cpu-1" })), ["cpu-1"]);
  assert.deepEqual(pressed(render("bnn", { lane: "cpu-1" })), ["cpu-4"]);
  assert.match(render("bnn"), /data-scope="cpu-1" aria-pressed="false" aria-disabled="true"/);
  assert.match(render("gpu"), /data-measure="bias_ess_per_1k_evals" aria-pressed="false" aria-disabled="true"/);
  assert.match(render("overview", { lane: "cpu-1" }), /Only run on four threads/);
});

const buttons = (html, attr) => [...html.matchAll(new RegExp(`data-${attr}="([^"]+)" aria-pressed="(true|false)"( aria-disabled="true")?`, "g"))]
  .map(([, id, on, off]) => ({ id, pressed: on === "true", disabled: Boolean(off) }));
const pressedIn = (html, attr) => buttons(html, attr).filter((b) => b.pressed).map((b) => b.id);
const cpuTabs = ["overview", "synthetic", "posteriordb", "applied", "bnn", "versions"];

test("every release defaults to per second on four threads and orders measures and lanes", () => {
  for (const { rev } of manifest.releases) {
    const render = viewer(bundle(rev));
    for (const tab of cpuTabs) {
      const html = render(tab);
      assert.deepEqual(buttons(html, "measure").map((b) => b.id), ["bias_ess_per_s", "bias_ess_per_1k_evals", "bias_ess", ...costs], `${rev} ${tab}`);
      assert.deepEqual(pressedIn(html, "measure"), ["bias_ess_per_s"], `${rev} ${tab}`);
      assert.deepEqual(buttons(html, "scope").slice(0, 2).map((b) => b.id), ["cpu-4", "cpu-1"], `${rev} ${tab}`);
      const four = buttons(html, "scope")[0];
      assert.equal(four.pressed, !four.disabled, `${rev} ${tab}`);
      assert.equal(pressedIn(html, "scope").length, 1, `${rev} ${tab}`);
    }
    assert.deepEqual(pressedIn(render("gpu"), "measure"), ["bias_ess_per_s"], rev);
  }
  const html = viewer(bundle(manifest.default_rev))();
  assert.match(html, />Per second<\/button>\s*<button[^>]*>Per 1k evals<\/button>\s*<button[^>]*>Per run<\/button>/);
  assert.match(html, />Four threads<\/button>\s*<button[^>]*>One thread<\/button>/);
  assert.deepEqual(pressedIn(html, "scope"), ["cpu-4"]);
});

test("releases missing rate measures or four-thread data fall back to recorded options", () => {
  const data = bundle("v0.7.2");
  const without = (cell, keys) => cell && { ...cell, ...Object.fromEntries(keys.map((k) => [k, null])) };
  const each = (cells, keys) => Object.fromEntries(Object.entries(cells ?? {}).map(([id, m]) => [id, without(m, keys)]));
  const strip = (keys) => viewer({ ...data, cascade_versions: { ...data.cascade_versions,
    targets: data.cascade_versions.targets.map((r) => ({ ...r, versions: each(r.versions, keys), nutpie: without(r.nutpie, keys) })) } },
  benchmarkRows(data).map((r) => ({ ...r, methods: each(r.methods, keys) })));

  const noSeconds = strip(["bias_ess_per_s"]);
  const onlyRuns = strip(["bias_ess_per_s", "bias_ess_per_1k_evals"]);
  for (const tab of cpuTabs) {
    assert.match(noSeconds(tab), /data-measure="bias_ess_per_s" aria-pressed="false" aria-disabled="true"/, tab);
    assert.deepEqual(pressedIn(noSeconds(tab), "measure"), ["bias_ess_per_1k_evals"], tab);
    assert.deepEqual(pressedIn(onlyRuns(tab), "measure"), ["bias_ess"], tab);
  }
  assert.deepEqual(pressedIn(noSeconds("gpu"), "measure"), ["bias_ess"]);

  const single = viewer({ ...data, cascade_versions: { ...data.cascade_versions,
    targets: data.cascade_versions.targets.filter((r) => r.lane === "cpu-1") } },
  benchmarkRows(data).filter((r) => r.lane === "cpu-1"));
  for (const tab of ["overview", "synthetic", "versions"]) {
    assert.match(single(tab), /data-scope="cpu-4" aria-pressed="false" aria-disabled="true"/, tab);
    assert.deepEqual(pressedIn(single(tab), "scope"), ["cpu-1"], tab);
  }
});

test("versions require nutpie and a version score on the same target and omit unrecorded runs", () => {
  const data = bundle("v0.7.2");
  const cell = { status: "ok", n_seeds: 1, diag_clean: 1, bias_ess: 4, bias_ess_per_s: 4 };
  const bare = { ...cell, bias_ess_per_s: null };
  const id = data.cascade_versions.versions[0].id;
  const [base] = data.cascade_versions.targets.filter((r) => r.lane === "cpu-4");
  const shown = (...pairs) => pressedIn(viewer({ ...data, cascade_versions: { ...data.cascade_versions,
    targets: pairs.map(([version, nutpie], i) => ({ ...base, target: "t" + i, versions: { [id]: version }, nutpie })) } })("versions"), "measure");
  assert.deepEqual(shown([cell, cell]), ["bias_ess_per_s"]);
  assert.deepEqual(shown([cell, bare]), ["bias_ess"]);
  assert.deepEqual(shown([bare, cell]), ["bias_ess"]);
  assert.deepEqual(shown([cell, bare], [bare, cell]), ["bias_ess"]);
  assert.deepEqual(shown([cell, null]), []);

  const rows = [cell, bare, { ...bare, status: "crash" }].map((c) => ({ versions: { [id]: c }, nutpie: { ...cell, bias_ess_per_s: 2 } }));
  const progress = versionProgress(rows, id, "bias_ess_per_s");
  assert.equal(progress.n, 2);
  assert.equal(progress.median, 1);
});

test("unrecorded measures leave no button active and extra CPU lanes follow four and one", () => {
  const data = bundle("v0.7.2");
  const rows = benchmarkRows(data).filter((r) => r.lane === "cpu-4" && r.suite === 0);
  const empty = viewer(data, rows.map((r) => ({ ...r, methods: Object.fromEntries(Object.entries(r.methods)
    .map(([id, m]) => [id, { ...m, bias_ess: null, bias_ess_per_s: null, bias_ess_per_1k_evals: null }])) })))("synthetic");
  assert.deepEqual(pressedIn(empty, "measure"), []);
  assert.ok(buttons(empty, "measure").every((b) => b.disabled));
  const eight = rows.map((r) => ({ ...r, lane: "cpu-8" }));
  assert.deepEqual(buttons(viewer(data, [...eight, ...rows])("synthetic"), "scope").map((b) => b.id), ["cpu-4", "cpu-1", "cpu-8"]);
  assert.deepEqual(pressedIn(viewer(data, eight)("synthetic"), "scope"), ["cpu-8"]);
});

test("version comparison computes standings and progress, and respects failures", () => {
  const sampleTargets = [
    {
      suite: 0,
      lane: "cpu-1",
      split: "dev",
      target: "exact_funnel_10d",
      dim: 10,
      nutpie: { status: "ok", bias_ess: 400, wall_s: 0.5, evals: 20000, ok_seeds: 8, n_seeds: 8 },
      versions: {
        "v0.2.0": { status: "abstain", bias_ess: null, wall_s: 1.2, evals: 50000, ok_seeds: 0, n_seeds: 8 },
        "v0.5.2": { status: "ok", bias_ess: 800, wall_s: 0.4, evals: 18000, ok_seeds: 8, n_seeds: 8 },
      },
    },
    {
      suite: 0,
      lane: "cpu-1",
      split: "dev",
      target: "exact_bimodal_2d",
      dim: 2,
      nutpie: { status: "ok", bias_ess: 100, wall_s: 0.2, evals: 10000, ok_seeds: 8, n_seeds: 8 },
      versions: {
        "v0.2.0": { status: "ok", bias_ess: 200, wall_s: 0.3, evals: 15000, ok_seeds: 8, n_seeds: 8 },
        "v0.5.2": { status: "ok", bias_ess: 600, wall_s: 0.25, evals: 12000, ok_seeds: 8, n_seeds: 8 },
      },
    },
  ];
  assert.equal(versionMeasure(sampleTargets[0].versions["v0.2.0"], "bias_ess"), null);
  assert.equal(versionMeasure(sampleTargets[0].versions["v0.2.0"], "wall_s"), 1.2);
  assert.equal(versionMeasure(sampleTargets[0].versions["v0.5.2"], "bias_ess"), 800);
  const st = versionStanding(sampleTargets, ["v0.2.0", "v0.5.2"], "bias_ess");
  assert.deepEqual(st.map((s) => [s.id, s.ok, s.median]), [["v0.2.0", 1, 200], ["v0.5.2", 2, 700]]);
  // A failed run counts as zero, so it lowers the median instead of leaving it.
  assert.deepEqual(versionProgress(sampleTargets, "v0.2.0", "bias_ess"),
    { n: 2, ahead: 1, median: 1, clean: { k: 0, n: 16 } });
  assert.equal(versionProgress(sampleTargets, "v0.5.2", "bias_ess").median, 4);
  assert.equal(versionProgress(sampleTargets, "v9", "bias_ess").n, 0);
});

test("the scale places zero, infinity and signed values", () => {
  const charts = runInNewContext(readFileSync(join(__dirname, "../web/charts.js"), "utf8") + "\nEvalCharts",
    { EvalResults: require("../web/results.js") })({ esc: String, fmt: String, label: String });
  const nll = charts.scale("joint_nll", [-0.5, 3, 77724]);
  assert.equal(nll.x(Infinity), 100);
  assert.ok(nll.x(-0.5) < nll.x(0) && nll.x(0) < nll.x(3));
  const skill = charts.scale("es_skill", [-0.17, 0.89]);
  assert.ok(skill.ticks.some((t) => t.v === 0) && skill.x(0.89) < 100);
  assert.equal(charts.scale("bias_ess", [5]).x(0), 0);
});

test("the BNN tab shows the papers' benchmarks once a release has them", () => {
  assert.doesNotMatch(viewer(v071)("bnn"), /Benchmarks from the papers/);
  assert.match(viewer(v072)("bnn"), /Benchmarks from the papers/);
  const row = (method, extra) => ({ target: "bnn_yacht_tanh3", method, status: ["ok"], wall_s: 2, evals: 1000, ...extra });
  const data = structuredClone(v071);
  data.friends.bnn_protocol = { rows: [
    row("numenomics", { access_contract: "whitebox", lppd: 1.9, rmse: 0.02 }),
    row("wiese_nuts", { lppd: 1.8, rmse: 0.03 }),
    row("wiese_nuts", { size: 128, lppd: 1.7, rmse: 0.01 }),
    row("izmailov_hmc", { status: ["ok", "timeout"] }),
  ] };
  const render = viewer(data);
  const block = (html) => html.split("<h2>Benchmarks from the papers</h2>")[1].split("<h2>Diagnostics</h2>")[0];
  const lppd = block(render("bnn"));
  for (const text of ["Yacht, 3 tanh", "Cascade, white-box", "NUTS, 1,274 chains", "size 128", "Long HMC"]) assert.ok(lppd.includes(text), text);
  assert.match(lppd, /best"[^>]*>1\.900</);
  assert.match(lppd, /title="ok, timeout">–/);
  assert.match(block(render("bnn", { paper: "rmse" })), /best"[^>]*>0\.010</);
  assert.doesNotMatch(render("applied"), /Benchmarks from the papers/);
});

test("split walltime (compile, warmup, sampling, total) renders in Diagnostics and GPU tables with dashes when unrecorded", () => {
  const cpuRows = benchmarkRows({
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "dev",
    per_case: {
      exact_bimodal_2d: {
        numenomics: {
          status: { ok: 2 },
          reliability: "ok",
          rungs: { Precision: 2 },
          bias_ess: { bias_ess: 800 },
          median_compile_s: 0.004,
          median_warmup_s: 0.12,
          median_sample_s: 0.18,
          median_total_s: 0.31,
          median_wall_s: 0.3,
          median_evals: 2000,
        },
        stanli: {
          status: { ok: 2 },
          reliability: "ok",
          rungs: { Precision: 2 },
          bias_ess: { bias_ess: 500 },
          median_compile_s: 0.016,
          median_warmup_s: 0.25,
          median_sample_s: 0.45,
          median_total_s: 0.72,
          median_wall_s: 0.7,
          median_evals: 5000,
        },
        walnutpie: {
          status: { ok: 2 },
          reliability: "ok",
          rungs: { Precision: 2 },
          bias_ess: { bias_ess: 420 },
          median_compile_s: 12.5,
          median_total_s: 14.0,
          median_wall_s: 1.5,
          median_evals: 6000,
        },
      },
    },
  });
  assert.equal(cpuRows[0].methods.stanli.compile_s, 0.016);
  assert.equal(cpuRows[0].methods.stanli.warmup_s, 0.25);
  assert.equal(cpuRows[0].methods.stanli.sample_s, 0.45);
  assert.equal(cpuRows[0].methods.stanli.total_s, 0.72);
  assert.equal(cpuRows[0].methods.walnutpie.warmup_s, undefined);
  assert.equal(cpuRows[0].methods.walnutpie.sample_s, null);

  const html = viewer(v072, cpuRows)("synthetic", { open: "exact_bimodal_2d" });
  for (const text of ["Walltime breakdown", "Compile", "Warmup", "Sampling", "Total", "Stanli", "12.5 s", "14.0 s", "<0.01 s"]) {
    assert.ok(html.includes(text), text);
  }
  // walnutpie has no warmup/sampling recorded -> renders dashes in Walltime breakdown
  const wallFold = html.split('data-fold="walltime"')[1].split("</details>")[0];
  assert.match(wallFold, /walnutpie<\/th><td>12\.5 s<\/td><td>–<\/td><td>–<\/td><td>14\.0 s<\/td>/);

  // GPU split walltime appears when present and stays absent on archived GPU releases.
  const gpuRows = benchmarkRows({
    schema_version: "v3.2-colab-gpu-t4",
    split: "gpu",
    runs: [
      {
        method: "numenomics_gpu_t4",
        precision: "fp64",
        s_exploratory: 1,
        s_standard: 1,
        metrics: {
          cases: [{
            case: "gpu_highd_bimodal_64d",
            ok: "2/2",
            bias_ess: 900,
            wall_s: 4.5,
            compile_s: 1.8,
            warmup_s: 1.1,
            sample_s: 1.6,
            total_s: 4.5,
          }],
        },
      },
      {
        method: "blackjax_nuts_t4",
        precision: "fp32",
        s_exploratory: 0.5,
        s_standard: 0.5,
        metrics: {
          cases: [{
            case: "gpu_highd_bimodal_64d",
            ok: "2/2",
            bias_ess: 200,
            wall_s: 8.0,
            compile_s: 3.0,
            warmup_s: 2.0,
            sample_s: 3.0,
            total_s: 8.0,
          }],
        },
      },
    ],
  });
  const gpuHtml = viewer(v072, gpuRows)("gpu");
  for (const text of ["Compile", "Warmup", "Sampling", "Total", "1.80 s", "3.00 s"]) {
    assert.ok(gpuHtml.includes(text), text);
  }
  // A null timing on one GPU peer must not coerce to 0 and block `best` on a finite peer.
  const gpuNullPeerRows = structuredClone(gpuRows);
  gpuNullPeerRows[0].methods.blackjax_nuts_t4.compile_s = null;
  const gpuNullHtml = viewer(v072, gpuNullPeerRows)("gpu");
  assert.match(gpuNullHtml, /class="best">1\.80 s<\/td>/);

  // Archived v0.5.2 without warmup/sampling/total renders cleanly with dashes where unrecorded.
  const archivedHtml = viewer(v052)("synthetic");
  assert.doesNotMatch(archivedHtml.replace(/<[^>]+>/g, " "), /NaN|undefined|Infinity/);
});

test("v08_* splits route to posteriordb and bnn sections and reportGroups while keeping v0.7.2 unchanged", () => {
  // v0.8 PosteriorDB / holdout / orthogonal splits -> posteriordb (not synthetic)
  assert.equal(sectionOf({ suite: 0, split: "v08_posteriordb", target: "pdb_diamonds" }), "posteriordb");
  assert.equal(
    sectionOf({ suite: 0, split: "v08_posteriordb_holdout", target: "pdb_radon_variable_intercept_slope_noncentered" }),
    "posteriordb",
  );
  assert.equal(sectionOf({ suite: 0, split: "v08_orthogonal", target: "pdb_varying_intercepts" }), "posteriordb");

  // v0.8 BNN split -> bnn (both regression bnn_* and classification friends_*_bnn)
  assert.equal(sectionOf({ suite: 0, split: "v08_bnn", target: "bnn_diabetes_tanh3" }), "bnn");
  assert.equal(sectionOf({ suite: 0, split: "v08_bnn", target: "friends_breast_cancer_bnn" }), "bnn");

  // v0.8 dev/val/holdout stay synthetic; v0.8 applied stays applied
  assert.equal(sectionOf({ suite: 0, split: "v08_dev", target: "exact_multimodal_4d" }), "synthetic");
  assert.equal(sectionOf({ suite: 0, split: "v08_applied", target: "friends_ordinal_j5_k4" }), "applied");
  assert.equal(sectionOf({ suite: 0, split: "v08_applied_v06", target: "friends_hmm_regime" }), "applied");

  // reportGroups keeps v08_posteriordb, v08_posteriordb_holdout, v08_orthogonal, and v08_bnn distinct
  const v08Rows = [
    { suite: 0, lane: "cpu-4", split: "v08_dev", target: "exact_multimodal_4d", methods: {} },
    { suite: 0, lane: "cpu-4", split: "v08_posteriordb", target: "pdb_diamonds", methods: {} },
    { suite: 0, lane: "cpu-4", split: "v08_posteriordb_holdout", target: "pdb_lotka_volterra", methods: {} },
    { suite: 0, lane: "cpu-4", split: "v08_orthogonal", target: "pdb_varying_intercepts", methods: {} },
    { suite: 0, lane: "cpu-4", split: "v08_bnn", target: "bnn_diabetes_tanh3", methods: {} },
    { suite: 0, lane: "cpu-4", split: "v08_bnn", target: "friends_breast_cancer_bnn", methods: {} },
  ];
  const groups = reportGroups(v08Rows);
  assert.deepEqual(
    groups.map((g) => [g.split, g.targets.length]),
    [
      ["v08_dev", 1],
      ["v08_posteriordb", 1],
      ["v08_posteriordb_holdout", 1],
      ["v08_orthogonal", 1],
      ["v08_bnn", 2],
    ],
  );

  // status === "unsupported" behaves cleanly like "unavailable" in outcome() and adaptBakeoff()
  assert.equal(outcome({ status: "unsupported" }), "missing");
  assert.equal(outcome({ seeds: { status: ["unsupported", "unsupported"] } }), "missing");
  const unsupAdapted = benchmarkRows({
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "v08_posteriordb",
    per_case: {
      pdb_diamonds: {
        numenomics: { status: { ok: 2 }, reliability: "ok", rungs: { Precision: 2 }, bias_ess: { bias_ess: 500 }, median_wall_s: 1.0, median_evals: 1000 },
        numenomics_ported: { n: 2, status: { unsupported: 2 }, reliability: null },
      },
    },
  });
  assert.deepEqual(Object.keys(unsupAdapted[0].methods), ["numenomics"]);

  // Mixed v08_frontier / v08_frontier_dev boards route by target prefix in both sectionOf() and reportGroups()
  for (const mixedSplit of ["v08_frontier", "v08_frontier_dev"]) {
    assert.equal(sectionOf({ suite: 0, split: mixedSplit, target: "pdb_diamonds" }), "posteriordb");
    assert.equal(sectionOf({ suite: 0, split: mixedSplit, target: "bnn_diabetes_tanh3" }), "bnn");
    assert.equal(sectionOf({ suite: 0, split: mixedSplit, target: "friends_breast_cancer_bnn" }), "bnn");
    assert.equal(sectionOf({ suite: 0, split: mixedSplit, target: "friends_ordinal_j5_k4" }), "applied");
    assert.equal(sectionOf({ suite: 0, split: mixedSplit, target: "exact_multimodal_4d" }), "synthetic");

    const mixedRows = [
      { suite: 0, lane: "cpu-4", split: mixedSplit, target: "exact_multimodal_4d", methods: {} },
      { suite: 0, lane: "cpu-4", split: mixedSplit, target: "pdb_diamonds", methods: {} },
      { suite: 0, lane: "cpu-4", split: mixedSplit, target: "friends_ordinal_j5_k4", methods: {} },
      { suite: 0, lane: "cpu-4", split: mixedSplit, target: "bnn_diabetes_tanh3", methods: {} },
      { suite: 0, lane: "cpu-4", split: mixedSplit, target: "friends_breast_cancer_bnn", methods: {} },
    ];
    assert.deepEqual(
      reportGroups(mixedRows).map((g) => [g.split, g.targets.length]),
      [
        [`${mixedSplit}/synthetic`, 1],
        [`${mixedSplit}/posteriordb`, 1],
        [`${mixedSplit}/applied`, 1],
        [`${mixedSplit}/bnn`, 2],
      ],
    );
  }

  // All 10 new v0.8 models have clean display labels in app.js and non-null dims in benchmarkRows()
  const v08NewModels = [
    ["pdb_diamonds", 26, "Diamonds GLM"],
    ["pdb_radon_variable_intercept_slope_noncentered", 175, "Radon varying slopes"],
    ["pdb_bym2_offset_only", 3845, "BYM2 spatial ICAR"],
    ["pdb_varying_intercepts", 57, "Varying intercepts logit"],
    ["pdb_stochastic_volatility", 203, "Stochastic volatility"],
    ["pdb_roaches_zinb", 28, "Roaches ZINB"],
    ["pdb_r2d2m2_multilevel", 51, "R2D2M2 multilevel"],
    ["pdb_gdsem_heteroscedastic", 220, "Heteroscedastic GDSEM"],
    ["pdb_mv_regression_lkj", 99, "Multivariate LKJ regression"],
    ["pdb_multinomial_hier", 75, "Hierarchical multinomial"],
  ];
  const sampleRun = {
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "v08_orthogonal",
    per_case: Object.fromEntries(
      v08NewModels.map(([cid]) => [
        cid,
        { numenomics: { status: { ok: 2 }, reliability: "ok", rungs: { Precision: 2 }, bias_ess: { bias_ess: 500 }, median_wall_s: 1.0, median_evals: 1000 } },
      ]),
    ),
  };
  const parsedRows = benchmarkRows(sampleRun);
  for (const [cid, expectedDim, expectedLabel] of v08NewModels) {
    const row = parsedRows.find((r) => r.target === cid);
    assert.ok(row, `missing row for ${cid}`);
    assert.equal(row.dim, expectedDim, `${cid} dim`);
    assert.equal(sectionOf(row), "posteriordb", `${cid} section`);
    const html = viewer(v072, [row])("posteriordb");
    assert.ok(html.includes(expectedLabel), `expected label ${expectedLabel} for ${cid}`);
  }

  // Archived v0.7.2 sectioning and reportGroups remain unchanged
  const v072Rows = benchmarkRows(v072);
  const bySection = Object.fromEntries(
    ["synthetic", "posteriordb", "applied", "bnn", "gpu"].map((s) => [s, v072Rows.filter((r) => sectionOf(r) === s).length]),
  );
  assert.deepEqual(bySection, { synthetic: 24, posteriordb: 16, applied: 11, bnn: 6, gpu: 3 });
});

test("divs_unreported renders n/a (never Clean) and legacy assigned_physical_cores never renders as host cores", () => {
  const rows = benchmarkRows({
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "v08_dev",
    per_case: {
      exact_bimodal_2d: {
        numenomics: {
          status: { ok: 2 },
          reliability: "ok",
          rungs: { Precision: 2 },
          bias_ess: { bias_ess: 800 },
          median_wall_s: 0.2,
          median_evals: 2000,
          median_max_rhat: 1.001,
          median_divs: 0,
          seed_diag_clean: [true, true],
          seed_max_rhat: [1.001, 1.002],
          seed_divs: [0, 0],
        },
        walnutpie: {
          status: { ok: 2 },
          reliability: "ok",
          rungs: { Precision: 2 },
          bias_ess: { bias_ess: 600 },
          median_wall_s: 1.0,
          median_evals: 4000,
          median_max_rhat: 1.003,
          divs_unreported: true,
          seed_diag_clean: [true, false],
          seed_max_rhat: [1.003, 1.12],
        },
      },
    },
  });
  assert.equal(rows[0].methods.walnutpie.divs_unreported, true);
  // cleanRuns and diagnosticHealth MUST NEVER credit divs_unreported (walnutpie) as "clean"
  assert.deepEqual(cleanRuns([rows[0].methods.walnutpie]), { k: 0, n: 0 });
  assert.equal(diagnosticHealth([rows[0].methods.walnutpie]).clean, 0);
  assert.equal(diagnosticHealth([rows[0].methods.walnutpie]).warnings, 1);
  assert.equal(rows[0].methods.walnutpie.gate, false);
  // Even when every walnutpie seed has diag_clean=true, divs_unreported still yields { k: 0, n: 0 } and gate=null
  const allConvWp = { divs_unreported: true, seeds: { diag_clean: [true, true] } };
  assert.deepEqual(cleanRuns([allConvWp]), { k: 0, n: 0 });
  assert.equal(diagnosticHealth([allConvWp]).clean, 0);
  assert.equal(diagnosticHealth([allConvWp]).warnings, 0);
  // Published v0.8.0 walnutpie aggregate cleanRuns is { k: 0, n: 0 } (unknown / n/a, never 0% or clean)
  const v080Wp = benchmarkRows(v080).map((r) => r.methods.walnutpie).filter(Boolean);
  assert.equal(v080Wp.length, 32);
  assert.deepEqual(cleanRuns(v080Wp), { k: 0, n: 0 });
  assert.equal(v080Wp.filter((m) => diagnosticHealth([m]).warnings > 0).length, 26);

  // Without divergence flags, a score carries the runs that passed and †, never a clean fraction.
  const twoModelRows = benchmarkRows({
    schema: "apin.run.v1",
    hardware_profile: "cpu-4",
    split: "v08_dev",
    per_case: {
      exact_bimodal_2d: {
        numenomics: { status: { ok: 2 }, reliability: "ok", rungs: { Precision: 2 }, bias_ess: { bias_ess: 800 }, median_wall_s: 0.2, median_evals: 2000, seed_diag_clean: [true, true] },
        walnutpie: { status: { ok: 2 }, reliability: "flagged", rungs: { Precision: 2 }, bias_ess: { bias_ess: 600 }, median_wall_s: 1.0, median_evals: 4000, divs_unreported: true, seed_diag_clean: [null, false] },
      },
      exact_student_t_4d: {
        numenomics: { status: { ok: 2 }, reliability: "ok", rungs: { Precision: 2 }, bias_ess: { bias_ess: 800 }, median_wall_s: 0.2, median_evals: 2000, seed_diag_clean: [true, true] },
        walnutpie: { status: { ok: 2 }, reliability: "ok", rungs: { Precision: 2 }, bias_ess: { bias_ess: 600 }, median_wall_s: 1.0, median_evals: 4000, divs_unreported: true, seed_diag_clean: [null, null] },
      },
    },
  });
  const overviewHtml = viewer(v080, twoModelRows)();
  assert.match(overviewHtml, /title="1 of 2 runs passed their diagnostics, divergences not reported"><span class="ratio unknown short">1\/2\u00a0<span class="unit">passed<\/span>\u00a0<span class="dagger">†/);
  assert.match(overviewHtml, /<span class="ratio" title="Diagnostics not recorded">N\/A<\/span>/);
  const synthHtml = viewer(v080, twoModelRows)("synthetic");
  assert.match(synthHtml, /class="state unknown divide" title="1 of 2 runs passed their diagnostics, divergences not reported">N\/A\u00a0<span class="dagger">†<\/span><small><span class="alert">1\/2/);

  const seeds = (run) => viewer(v080, rows)("synthetic", { open: "exact_bimodal_2d", run }).split("<h3>Every run</h3>")[1].split("</table>")[0];
  const html = viewer(v080, rows)("synthetic", { open: "exact_bimodal_2d" });
  assert.doesNotMatch(html, /runs clean[^"]*divergences not reported/, "walnutpie must never be credited as 2 of 2 runs clean");
  // A converged walnutpie run has no divergence count, so it is N/A and never clean.
  const [, first, second] = seeds("walnutpie").split("<tbody>")[1].split("<tr>");
  assert.match(first, /N\/A.*†[\s\S]*N\/A.*†/);
  assert.doesNotMatch(first, /clean</);
  assert.match(second, />not clean</);
  assert.match(seeds("numenomics").split("<tbody>")[1], />clean</);

  // v0.8.0 provenance never displays "2 cores" from legacy pinned-shard physical_cores
  assert.equal(v080.provenance.host.host_physical_cores, null);
  assert.equal(v080.provenance.host.assigned_physical_cores, 2);
  assert.equal("physical_cores" in v080.provenance.host, false);
  assert.ok(!html.includes("2 cores"), "v0.8.0 hardware provenance must not display pinned 2 cores as host cores");
});

test("convergence, divergences and accuracy are separate questions", () => {
  const { runsOf, breakdown } = require("../web/results.js");
  const cell = (seeds, extra) => ({ n_draws: 4000, seeds: { status: Array(4).fill("ok"), ...seeds }, ...extra });
  const near = cell({ max_rhat: [1, 1, 1, 1], divs: [0, 1, 0, 0], diag_clean: [true, false, true, true], rung: Array(4).fill("Precision"), bias_ess: [90, 90, 90, 90] });
  const far = cell({ max_rhat: [2.4, 2.1, 1.9, 2.2], divs: [900, 700, 500, 538], diag_clean: Array(4).fill(false), rung: Array(4).fill("none") });
  assert.equal(breakdown([near]).state, "near");
  assert.deepEqual(breakdown([near]).converged, { k: 4, n: 4 });
  assert.deepEqual(breakdown([near]).divergenceFree, { k: 3, n: 4 });
  assert.equal(breakdown([far]).state, "far");
  assert.equal(breakdown([far]).divergences, 2638);
  assert.deepEqual(breakdown([near, far]).accurate, { k: 4, n: 8 });
  // Precise but wrong: clean diagnostics with a failed referee.
  const silent = cell({ max_rhat: [1, 1, 1, 1], divs: [0, 0, 0, 0], diag_clean: Array(4).fill(true), rung: ["none", "Precision", "Precision", "Precision"] });
  assert.deepEqual(runsOf(silent).map((run) => run.flag), ["silent_fail", "clean", "clean", "clean"]);
  assert.deepEqual([breakdown([silent]).silent.k, breakdown([silent]).silent.n], [1, 4]);
  // An unfinished run counts against every question, also one that recorded zero divergences.
  const stopped = cell({ status: ["ok", "ok", "ok", "timeout"], max_rhat: [1, 1, 1, null], divs: [0, 0, 0, 0], diag_clean: [true, true, true, null] });
  for (const key of ["completed", "converged", "divergenceFree", "clean"]) assert.deepEqual(breakdown([stopped])[key], { k: 3, n: 4 }, key);
  // A sampler without divergence flags is neither clean nor divergence-free.
  const silentOnDivs = cell({ max_rhat: [1, 1, 1, 1], divs: Array(4).fill(null), diag_clean: Array(4).fill(null) }, { divs_unreported: true });
  assert.equal(breakdown([silentOnDivs]).state, "partial");
  assert.equal(breakdown([silentOnDivs]).divergenceFree.n + breakdown([silentOnDivs]).clean.n, 0);
  assert.deepEqual(breakdown([]).converged, { k: 0, n: 0 });
});

test("the diagnostics section does not turn one divergence or zero silent failures into a red zero", () => {
  const render = viewer(bundle("v0.8.0"));
  const section = (html) => html.split("<h2>Diagnostics</h2>")[1];
  const overview = section(render());
  assert.match(overview, /<b class="good">0 silent failures<\/b><small>among 127 clean runs<\/small>/);
  assert.doesNotMatch(overview.replace(/<[^>]+>/g, " "), /\b0\/127\b/);
  assert.match(overview, /N\/A\u00a0<span class="dagger">†<\/span>/);
  assert.match(overview, /Upstream <code>walnutpie<\/code> does not emit per-draw divergence flags; excluded from the divergence-free \(<code>clean<\/code>\) rate\./);
  const gdsem = section(render("posteriordb")).split("Heteroscedastic GDSEM")[1].split("</tr>")[0];
  assert.match(gdsem, /class="state some"[^>]*3 of 4 runs clean, 4 of 4 runs converged \(worst R̂ 1\.01\), 1 divergence">3\/4\u00a0<span class="unit">clean<\/span><small>1 divergence<\/small>/);
  const bym2 = section(render("posteriordb")).split("BYM2 spatial ICAR")[1].split("</tr>")[0];
  assert.match(bym2, /class="state unfinished"[^>]*>0\/4\u00a0<span class="unit">finished<\/span><\/td>/);
  // Older releases stored walnutpie's silence as zeros. It is unknown there too.
  assert.match(section(viewer(bundle("v0.7.2"))()).split("walnutpie</th>")[1].split("</tr>")[0], /N\/A/);
});

test("every score carries its fraction of clean runs before a model is opened", () => {
  const seeds = (extra) => ({ n_draws: 4000, seeds: { status: Array(4).fill("ok"), max_rhat: [1, 1, 1, 1], divs: [0, 0, 0, 0], diag_clean: Array(4).fill(true), ...extra } });
  const kind = (extra, more) => { const x = verdict({ ...seeds(extra), ...more }); return x && `${x.kind} ${x.k}/${x.n} ${x.word}`; };
  assert.equal(kind({}), "clean 4/4 clean");
  assert.equal(kind({ divs: [0, 3, 0, 0], diag_clean: [true, false, true, true] }), "some 3/4 clean");
  // No clean run, but a sampler that converged is not in the same state as one that did not.
  assert.equal(kind({ divs: [1, 3, 2, 5], diag_clean: Array(4).fill(false) }), "diverged 0/4 clean");
  assert.equal(kind({ max_rhat: [2, 2, 1, 2], divs: [1, 3, 2, 5], diag_clean: Array(4).fill(false) }), "none 0/4 clean");
  assert.equal(kind({ status: Array(4).fill("timeout"), max_rhat: Array(4).fill(null), divs: Array(4).fill(null), diag_clean: Array(4).fill(null) }), "unfinished 0/4 finished");
  assert.equal(kind({ max_rhat: [1, 1, 1.2, 1], divs: Array(4).fill(null), diag_clean: [null, null, false, null] }, { divs_unreported: true }), "unknown 3/4 converged");
  assert.equal(verdict({ n_draws: 4000 }), null);

  const render = viewer(bundle("v0.8.0"));
  const results = (html) => html.split("<h2>Results</h2>")[1].split("<h2>Diagnostics</h2>")[0];
  const overview = results(render());
  const scored = [...overview.matchAll(/<td class="[^"]*" style="--tint[^>]*>([\s\S]*?)<\/td>/g)].map((x) => x[1]);
  assert.ok(scored.length > 250);
  for (const cell of scored) assert.match(cell, /<small><span title="[^"]+"><span class="ratio (clean|some|diverged|none|unknown)( short)?">\d\/4\u00a0/);
  // The legend shows each kind on the page, and no bare warning mark is left on any tab.
  const key = overview.split('class="clean-key"')[1].split("</ul>")[0];
  for (const name of ["clean", "some", "diverged", "none", "unfinished", "unknown"]) assert.ok(key.includes(`<span class="ratio ${name}">`), name);
  for (const tab of ["overview", "synthetic", "posteriordb", "applied", "bnn", "gpu", "versions"]) assert.doesNotMatch(render(tab), /[▲△]/, tab);
  assert.match(results(render("gpu")), />0\/8\u00a0<span class="unit">clean</);
  assert.doesNotMatch(results(render("simulation")), /clean-key|class="ratio/);
});

test("the Versions tab uses the same verdicts as the other tabs", () => {
  const data = bundle("v0.8.0");
  const cell = (target, lane, id) => data.cascade_versions.targets.find((r) => r.target === target && r.lane === lane).versions[id];
  const short = (x) => x && `${x.kind} ${x.k}/${x.n} ${x.word}`;
  // Eight timeouts, and eight converged runs with a median of 710 divergences.
  assert.equal(short(versionVerdict(cell("friends_breast_cancer_bnn", "cpu-4", "v0.3.0"))), "unfinished 0/8 finished");
  assert.equal(short(versionVerdict(cell("exact_funnel_10d", "cpu-1", "v0.3.0"))), "diverged 0/8 clean");
  // On four threads two of the eight runs timed out, so not all converged.
  assert.equal(short(versionVerdict(cell("exact_funnel_10d", "cpu-4", "v0.3.0"))), "none 0/8 clean");
  const base = { status: "ok", ok_seeds: 4, n_seeds: 4, diag_clean: 0, max_rhat: 1.01, divs: 3 };
  assert.equal(short(versionVerdict(base)), "diverged 0/4 clean");
  assert.equal(short(versionVerdict({ ...base, max_rhat: 1.2 })), "none 0/4 clean");
  assert.equal(short(versionVerdict({ ...base, max_rhat: null })), "none 0/4 clean");
  assert.equal(short(versionVerdict({ ...base, diag_clean: 4 })), "clean 4/4 clean");
  assert.equal(short(versionVerdict({ ...base, diag_clean: 3 })), "some 3/4 clean");
  assert.equal(short(versionVerdict({ ...base, ok_seeds: undefined, seed_status: Array(4).fill("crash") })), "unfinished 0/4 finished");
  for (const x of [null, {}, { ...base, diag_clean: null }, { ...base, n_seeds: "4" }]) assert.equal(versionVerdict(x), null);

  // Where both tabs show the same runs, they agree.
  let compared = 0;
  for (const r of benchmarkRows(v080).filter((r) => r.suite < 2 && r.lane === "cpu-4")) {
    const versions = data.cascade_versions.targets.find((t) => t.target === r.target && t.lane === "cpu-4").versions;
    for (const [id, version] of [["numenomics", "v0.8.0"], ["cascade_v06_blackbox", "v0.8.0-blackbox"]]) {
      assert.deepEqual(versionVerdict(versions[version]), verdict(r.methods[id]), `${r.target} ${version}`);
      compared++;
    }
  }
  assert.equal(compared, 64);

  const shown = (html, name) => html.split('class="expanded"')[1].split(`<span class="name">${name}`)[1].split('class="row sub"')[0];
  const four = viewer(data)("versions", { open: "v0.3.0" });
  assert.match(shown(four, "Breast cancer"), /<span class="ratio unfinished">0\/8\u00a0<span class="unit">finished</);
  const one = viewer(data)("versions", { open: "v0.3.0", lane: "cpu-1" });
  assert.match(shown(one, "Funnel"), /<span class="ratio diverged">0\/8\u00a0<span class="unit">clean</);
  // The legend explains the kinds that this table shows.
  const key = four.split('class="expanded"')[1].split('class="clean-key"')[1].split("</ul>")[0];
  for (const kind of ["clean", "some", "diverged", "none", "unfinished"]) assert.ok(key.includes(`<span class="ratio ${kind}">`), kind);
  // It speaks of medians here, because the cell does not say what every run did. The other tabs know every run.
  const meaning = (html, kind) => html.split('class="clean-key"')[1].split("</ul>")[0].split(`<span class="ratio ${kind}">`)[1].split("</li>")[0].replace(/^.*<\/span>/, "").trim();
  const versionsPage = four.split('class="expanded"')[1];
  assert.match(meaning(versionsPage, "diverged"), /All finished, with a median R̂ of at most 1\.05 and a median of more than 0 divergences/);
  assert.match(meaning(versionsPage, "none"), /Some did not finish, or the medians/);
  assert.doesNotMatch(key, /all converged|Each had divergences|some did not converge/);
  assert.match(meaning(viewer(data)("posteriordb"), "diverged"), /all converged\. Each had divergences/);
});

test("no field of an inspected file reaches the page as markup", () => {
  const { parity } = require("../web/source.js");
  const evil = "<img src=x onerror=alert(1)>";
  const receipt = { max_lp_rel: 1e-14, max_grad_rel: 2e-14, max_theta_err: 1e-15, n_probes: 16 };
  const row = (extra) => ({ target: "pdb_garch11", split: "v08_posteriordb", suite: 0, parity_receipt: { ...receipt, ...extra } });
  assert.match(parity(row({}), null), /\(16 probes, /);
  assert.match(parity(row({ n_probes: 0 }), null), /\(0 probes, /);
  for (const n_probes of [evil, [evil], { toString: () => evil }, "16", -1, 1.5, NaN, Infinity, null, true])
    assert.doesNotMatch(parity(row({ n_probes }), null), /probes|<img/, String(n_probes));
  for (const key of ["max_lp_rel", "max_grad_rel", "max_theta_err", "stale", "url", "note"])
    assert.doesNotMatch(parity(row({ [key]: evil }), null), /<img/, key);
  // The same receipt from the bundle instead of the row.
  assert.doesNotMatch(parity({ target: "pdb_garch11", split: "", suite: 0 }, { models: { pdb_garch11: { parity: { ...receipt, n_probes: evil } } } }), /<img/);

  const hostile = (change) => { const data = structuredClone(bundle("v0.8.0")); change(data); return viewer(data); };
  const target = (data, name) => data.paper_evals.targets.find((t) => t.target === name);
  const pages = {
    n_probes: hostile((d) => { target(d, "pdb_garch11").parity_receipt = { ...receipt, n_probes: evil }; })("posteriordb", { open: "pdb_garch11" }),
    warmup: hostile((d) => { d.provenance.budget["cpu-4"].warmup = evil; })("posteriordb", { open: "pdb_garch11" }),
    n_eval: hostile((d) => { for (const t of d.prism_sbi.targets) t.protocol = { ...t.protocol, n_eval: evil }; })("simulation"),
    versions: hostile((d) => { for (const t of d.cascade_versions.targets) for (const c of Object.values(t.versions)) Object.assign(c, { diag_clean: evil, n_seeds: evil, ok_seeds: evil, max_rhat: evil, divs: evil, seed_status: [evil] }); })("versions", { open: "v0.3.0" }),
  };
  for (const [name, html] of Object.entries(pages)) { assert.ok(html.length > 5000, name); assert.ok(!html.includes("<img src=x"), name); }
});

test("the page links to the docs instead of repeating them", () => {
  const { docs, doc } = require("../web/source.js");
  const render = viewer(bundle("v0.8.0"));
  const links = (html) => new Set([...html.matchAll(/<a class="doc" href="([^"]+)"/g)].map((x) => x[1]));
  const root = "https://numenomics.com/docs/";
  const main = ["compiler/passes/", "compiler/certificates/", "compiler/passes/#compile-time-passes-and-cascade-runtime"].map((x) => root + x);
  for (const link of main) {
    assert.ok(links(render()).has(link), link);
    assert.ok(links(render("posteriordb", { open: "pdb_garch11" }).split('class="detail drawer"')[1]).has(link), `drawer ${link}`);
  }
  assert.ok(links(render("versions")).has(main[0]));
  // Astro serves these pages with a trailing slash. A fragment follows it.
  for (const { path, text } of Object.values(docs)) { assert.match(path, /^[a-z/-]+\/(#[a-z0-9-]+)?$/); assert.ok(text.length < 110); }
  assert.match(doc("certificates"), /target="_blank" rel="noopener" title="[^"]+">Certificates &amp; Lean 4<\/a>$/);
});

test("mode legend and docs links sit above the results and no page says unsalted", () => {
  const render = viewer(bundle("v0.8.0"));
  for (const tab of ["overview", "synthetic", "posteriordb", "applied", "bnn"]) {
    const above = render(tab).split("<h2>Results</h2>")[0];
    for (const text of ["Black-Box (BridgeStan)", "White-Box (Stan → .num)", "Compiler Pipeline</a>", "Certificates &amp; Lean 4</a>", "Cascade runtime</a>"]) assert.ok(above.includes(text), tab);
    // No BNN has a .num version yet, so its tab does not explain a mode it cannot show.
    assert.equal(above.includes("Native (.num)"), tab !== "bnn", tab);
  }
  for (const tab of ["overview", "synthetic", "posteriordb", "applied", "bnn", "gpu", "simulation", "versions"])
    assert.doesNotMatch(render(tab), /salted/i);
});

test("the drawer compares all contenders and lists every seed of the chosen one", () => {
  const render = viewer(bundle("v0.8.0"));
  const html = render("posteriordb", { open: "pdb_gdsem_heteroscedastic", run: "cmdstan_diag_e" });
  const drawer = html.split('class="detail drawer"')[1].split('<button class="row"')[0];
  assert.match(drawer, /Untransformed public Stan/);
  assert.match(drawer, /4 runs per sampler, each 4 chains × \(1,000 warmup \+ 1,000 draws\)/);
  const heads = [...drawer.split("</thead>")[0].matchAll(/<th scope="col"[^>]*>([^<]+)</g)].map((x) => x[1]);
  assert.deepEqual(heads, ["Sampler", "max R̂", "Bulk-ESS", "Tail-ESS", "Bulk-ESS/s", "Tail-ESS/s", "Bias-ESS/s", "RefereeV2", "Divergences", "E-BFMI", "Wall", "Compile", "Total", "ESS, warm", "ESS, cold", "Bias-ESS", "Peak"]);
  assert.match(drawer, /<b>Cascade, native<\/b>/);
  const seeds = drawer.split("<h3>Every run</h3>")[1].split("</table>")[0];
  assert.deepEqual(buttons(seeds, "run").filter((b) => b.pressed).map((b) => b.id), ["cmdstan_diag_e"]);
  assert.equal(seeds.split("<tbody>")[1].match(/<tr>/g).length, 4);
  assert.match(seeds, />not clean</);
  assert.match(drawer, /records the tier, not the five values/);
  assert.doesNotMatch(drawer, /Heat and clock/);
  const sealed = render("posteriordb", { open: "pdb_lotka_volterra", pane: "source" });
  assert.match(sealed, /class="sealed-card"><b>Private holdout \(sealed\)/);
  assert.doesNotMatch(sealed, /<pre|data-playground/);
});

test("fields of later releases appear without a change to the page", () => {
  const data = structuredClone(bundle("v0.8.0"));
  const target = data.paper_evals.targets.find((t) => t.target === "pdb_garch11");
  const stats = { T1_location: 0.0123, T2_copula: 0.02, T3_sliced_w1: 0.03, T4_mmd2: 0.04, T5_domain: 0.05 };
  Object.assign(target.methods.numenomics.seeds, { ebfmi: [0.91, 0.87, 1.1, 1], referee: Array(4).fill({ stats }), compile_s: [1, 1, 1, 1] });
  target.parity_receipt = { max_lp_rel: 1e-14, max_grad_rel: 2e-14, n_probes: 16 };
  data.provenance.thermal_audit = { [target.suite]: { passed: false, reason: "clock <drift>", max_freq_spread_pct: 3.2, max_temp_spread_c: 1.5, throttle_events: 1,
    per_method: { nutpie: { median_freq_mhz: 4200, median_pkg_temp_c_mean: 61 } } } };
  const html = viewer(data)("posteriordb", { open: "pdb_garch11" });
  assert.match(html, /<td>0\.87<\/td>/);
  assert.match(html, /T1 Location<\/th>[\s\S]*<td>0\.012<\/td>/);
  assert.match(html, /Did not pass<\/span>: clock speed differed by 3\.20% between samplers, temperature by 1\.50 °C, 1 throttle event\. clock &lt;drift&gt;/);
  assert.match(html, /4,200\u00a0MHz/);
  assert.match(html, /log density 1\.0 × 10<sup>−14<\/sup>, gradient 2\.0 × 10<sup>−14<\/sup> \(16 probes/);
});

test("heat separates orders of magnitude evenly and keeps the order of the values", () => {
  const near = (actual, expected) => actual.forEach((x, i) => assert.ok(Math.abs(x - expected[i]) < 1e-12, `${actual} against ${expected}`));
  assert.equal(HEAT_DECADES, 4);
  const values = [1, 3, 10, 100, 10000];
  const strengths = heat(values);
  near(strengths, [0, Math.log10(3) / 4, 0.25, 0.5, 1]);
  strengths.slice(1).forEach((x, i) => assert.ok(x - strengths[i] > 0.1, `${values[i]} and ${values[i + 1]}`));
  // Colour encodes the ratio to the best, whatever the unit and the order of the columns.
  near(heat([10000, 1, 100, 3, 10]), [1, 0, 0.5, Math.log10(3) / 4, 0.25]);
  near(heat(values.map((v) => v * 1e-9)), strengths);
  // A near tie does not become a contrast between the two ends of the ramp.
  assert.ok(heat([100, 98])[1] > 0.99);
});

test("heat is finite and calm for ties, zeros and missing values", () => {
  assert.deepEqual(heat([7, 7, 7]), [1, 1, 1]);
  assert.deepEqual(heat([1e-9, 1e-9]), [1, 1]);
  assert.deepEqual(heat([5]), [1]);
  assert.deepEqual(heat([]), []);
  assert.deepEqual(heat([0, 0]), [0, 0]);
  assert.deepEqual(heat([null, undefined, NaN, Infinity, -Infinity, -3, 0, "9", 2]), [0, 0, 0, 0, 0, 0, 0, 0, 1]);
  // Beyond the window, and at the ends of the number range, strength stays within 0 and 1.
  assert.deepEqual(heat([1e-7, 1e3]), [0, 1]);
  assert.deepEqual(heat([Number.MIN_VALUE, Number.MAX_VALUE]), [0, 1]);
});

test("score and version tables use the log scale, and shares stay linear", () => {
  const render = viewer(bundle("v0.8.1"));
  const [results, diagnostics] = render().split("<h2>Results</h2>")[1].split("<h2>Diagnostics</h2>");
  const key = results.split('class="heat-key"')[1].split("</p>")[0];
  assert.match(key, /log scale/);
  assert.deepEqual([...key.matchAll(/--tint:([\d.]+)%">([^<]+)</g)].map((x) => [Number(x[1]), x[2]]),
    [[100, "Best"], [76.5, "10×"], [53, "100×"], [29.5, "1,000×"], [6, "10,000×+"]]);
  // The HMM row runs from 419 to 0.0004 per second. The linear scale gave 2.83 the lowest tint.
  const hmm = results.split("HMM regime switching")[1].split("</tr>")[0];
  const tints = [...hmm.matchAll(/class="heat[^"]*" style="--tint:([\d.]+)%">([\d.,]+)</g)].map((x) => ({ tint: Number(x[1]), value: Number(x[2].replace(",", "")) }));
  assert.ok(tints.length >= 6);
  const sorted = [...tints].sort((a, b) => b.value - a.value);
  assert.equal(sorted[0].tint, 100);
  assert.ok(sorted[1].tint > 45 && sorted[1].tint < 53, `${sorted[1].tint}`);
  sorted.slice(1).forEach((x, i) => assert.ok(x.tint <= sorted[i].tint));
  assert.doesNotMatch(diagnostics, /heat-key|class="heat/);

  const versions = render("versions").split("<h2>Results</h2>")[1].split("<h2>Diagnostics</h2>");
  assert.match(versions[0], /class="heat-key"[\s\S]*<td class="heat" style="--tint:100\.0%"/);
  assert.doesNotMatch(versions[1], /class="heat/);
  for (const tab of ["gpu", "simulation"]) assert.doesNotMatch(render(tab), /class="heat/, tab);
});

/* v0.8.1 with the costs that v0.10.0 records, by the formula of apin_eval/diagnostics.py. */
const [WARM, COLD, BIAS, RSS] = costs;
function v010() {
  const data = structuredClone(bundle("v0.8.1"));
  for (const { methods } of data.paper_evals.targets) for (const { apin, seeds } of Object.values(methods)) {
    const ok = seeds.status.every((x) => x === "ok") && seeds.max_rhat.every((x) => x != null && x <= 1.05);
    const sampling = apin.sampling_s ?? apin.sample_s ?? apin.wall_s;
    const to400 = (ess) => (ok && ess > 0 && apin.wall_s > 0 ? apin.wall_s - sampling + (sampling * 400) / ess : null);
    apin[WARM] = to400(Math.min(apin.min_ess_bulk, apin.min_ess_tail));
    apin[COLD] = apin[WARM] && apin[WARM] + (apin.compile_s ?? 0);
    apin[BIAS] = to400(apin.bias_ess);
    apin[RSS] = 180;
  }
  return data;
}
/* One model with the given cells, as an uploaded apin.run.v1 document. */
const upload010 = (cells, target = "exact_bimodal_2d") => ({ schema: "apin.run.v1", hardware_profile: "cpu-4", split: "dev", per_case: { [target]:
  Object.fromEntries(Object.entries(cells).map(([id, extra]) => [id, { status: { ok: 2 }, bias_ess: { bias_ess: 100 }, median_wall_s: 2, seed_max_rhat: [1.001, 1.002], seed_divs: [0, 0], seed_diag_clean: [true, true], ...extra }])) } });
const scoreRow = (html) => html.split("<h2>Results</h2>")[1].split(">Bimodal</button></th>")[1].split("</tr>")[0].split("</td>").slice(0, -1);
const cellText = (html) => html.replace(/<small>[\s\S]*/, "").replace(/<[^>]+>/g, "");

test("costs have a unit, three digits and no zero", () => {
  const { fmt } = runInNewContext("({ fmt })", viewerContext());
  const show = (key, ...xs) => xs.map((x) => fmt(x, key).replace("\u00a0", " "));
  for (const key of [WARM, COLD, BIAS])
    assert.deepEqual(show(key, 0.000001, 0.00042, 0.0123, 0.9994, 0.9996, 1.234, 59.94, 59.96, 90, 3599, 7200),
      ["<0.01 ms", "0.42 ms", "12.3 ms", "999 ms", "1.00 s", "1.23 s", "59.9 s", "1.00 min", "1.50 min", "1.00 h", "2.00 h"]);
  assert.deepEqual(show(RSS, 0.5, 64, 312.5, 1023.4, 1023.6, 1536, 20480), ["0.50 MB", "64.0 MB", "313 MB", "1,023 MB", "1.00 GB", "1.50 GB", "20.0 GB"]);
  for (const key of costs) assert.deepEqual(show(key, null, undefined, NaN, 0, -1, Infinity), Array(6).fill("–"));
});

test("lower costs shade stronger on the same log scale", () => {
  const near = (actual, expected) => actual.forEach((x, i) => assert.ok(Math.abs(x - expected[i]) < 1e-12, `${actual}`));
  near(heat([0.01, 0.1, 1, 100, 1000], true), [1, 0.75, 0.5, 0, 0]);
  near(heat([null, 0, NaN, -1, 2], true), [0, 0, 0, 0, 1]);
  const cells = Object.fromEntries([["nutpie", 1], ["numpyro", 10], ["stanli", 100]].map(([id, x]) => [id, { [WARM]: x, [COLD]: x, [BIAS]: x, median_max_rss_mb: 50 * x }]));
  const render = viewer(upload010(cells));
  for (const key of costs) {
    const html = render("overview", { ess: key });
    assert.deepEqual(scoreRow(html).map((x) => /--tint:([\d.]+)%/.exec(x)?.[1]), ["100.0", "76.5", "53.0"], key);
    assert.match(html, /lower is better\. Stronger colour/);
    assert.match(html, /Times above the best, log scale/);
    assert.deepEqual([...winners(benchmarkRows(upload010(cells))[0], key)], ["nutpie"]);
  }
  assert.match(render("overview"), /higher is better\. Stronger colour[\s\S]*Times below the best, log scale/);
});

test("a cell without a cost shows a dash with its reason and never wins", () => {
  const bad = { seed_max_rhat: [1.001, 1.4], seed_diag_clean: [true, false] };
  const doc = upload010({
    nutpie: { [WARM]: 3, [COLD]: 4, [BIAS]: 5, max_rss_mb: 900, median_max_rss_mb: 800 },
    numpyro: { ...bad, [WARM]: null, [COLD]: null, [BIAS]: null, median_max_rss_mb: 40 },
    stanli: { [WARM]: 0, [COLD]: 0, [BIAS]: 0, median_max_rss_mb: 0 },
    // A file that records a time in spite of a run that did not converge.
    walnutpie: { ...bad, [WARM]: 0.001, [COLD]: 0.001, [BIAS]: 0.001 },
    cmdstan_diag_e: {},
  });
  const [row] = benchmarkRows(doc), render = viewer(doc);
  const ids = Object.keys(row.methods);
  for (const key of costs) {
    assert.deepEqual([...winners(row, key)], ["nutpie"], key);
    assert.deepEqual(standing([row], ids, key)[0].id, "nutpie");
  }
  for (const key of [WARM, COLD, BIAS]) {
    const cells = scoreRow(render("overview", { ess: key }));
    assert.deepEqual(cells.map(cellText).slice(1), ["–", "–", "–", "–"], key);
    assert.match(cells[0], /--tint:100\.0%/);
    assert.match(cells[1], /title="Some runs did not converge, so there is no time to 400"/);
    assert.match(cells[2], /title="No time to 400: every run must converge/);
    assert.match(cells[4], /title="Not recorded\. Releases before v0\.10\.0/);
    cells.slice(1).forEach((x) => assert.doesNotMatch(x, /class="heat/));
  }
  // Memory is still a reading when a run did not converge, but it sets no best and takes no colour.
  const memory = scoreRow(render("overview", { ess: RSS }));
  assert.deepEqual(memory.map(cellText), ["800\u00a0MB", "40.0\u00a0MB", "–", "–", "–"]);
  assert.match(memory[0], /--tint:100\.0%/);
  assert.match(memory[1], /class="flat"><span role="img" title="Some runs did not converge, so it is not compared"/);
  assert.equal(costGap({ status: ["ok", "timeout"], [WARM]: null }, WARM), "Some runs did not finish");
});

test("releases without costs keep their page, disable the switches and explain the dashes", () => {
  for (const { rev } of manifest.releases) {
    const render = viewer(bundle(rev));
    for (const tab of cpuTabs) {
      const html = render(tab);
      const off = buttons(html, "measure").filter((b) => costs.includes(b.id));
      assert.ok(off.length === 4 && off.every((b) => b.disabled && !b.pressed), `${rev} ${tab}`);
      assert.match(html, tab === "versions" ? /role="tooltip"[^>]*>Not compared between versions</ : /role="tooltip"[^>]*>Not recorded here\. Releases before v0\.10\.0 do not have it</);
      assert.doesNotMatch(html, /cost-key|class="flat"[^>]*not compared/);
      // A reader who arrives with a cost selected gets the default measure, not an empty page.
      if (rev === manifest.default_rev) assert.equal(render(tab, { ess: WARM }), html, `${rev} ${tab}`);
    }
  }
  const drawer = viewer(bundle("v0.8.1"))("synthetic", { open: "exact_multimodal_4d" }).split('class="detail drawer"')[1];
  assert.match(drawer, /<span role="img" title="Not recorded\. Releases before v0\.10\.0 do not have it" aria-label="[^"]+">–<\/span>/);
  assert.doesNotMatch(drawer, /To 400 ESS, warm|>Peak memory</);
});

test("a release with costs shows them in every CPU tab and in the drawer", () => {
  const data = v010();
  const render = viewer(data);
  for (const tab of ["overview", "synthetic", "posteriordb", "applied", "bnn"]) for (const key of costs) {
    const html = render(tab, { ess: key });
    assert.deepEqual(pressedIn(html, "measure"), [key], `${tab} ${key}`);
    assert.match(html, /class="cost-key"/);
    assert.doesNotMatch(html.replace(/<[^>]+>/g, " "), /NaN|undefined|Infinity|null/);
    assert.doesNotMatch(html, />0(?:\.0+)?\u00a0(?:ms|s|min|h|MB|GB)</);
  }
  const key = render("overview", { ess: COLD }).split('class="cost-key"')[1].split("</dl>")[0];
  assert.match(key, /<div class="chosen"><dt>ESS, cold<\/dt>/);
  assert.equal(key.match(/<s>Compile<\/s>/g).length, 2);
  // The default view is the same page as before, apart from the switches.
  const page = (html) => html.replace(/<div class="controls">[\s\S]*?<h2>/, "<h2>");
  assert.equal(page(render("overview")), page(viewer(bundle("v0.8.1"))("overview")));
});

test("the drawer lists the costs of every sampler and every seed", () => {
  const doc = upload010({ nutpie: { [WARM]: 0.25, [COLD]: 12, [BIAS]: 90, max_rss_mb: 2048, median_max_rss_mb: 1536,
    [`seed_${WARM}`]: [0.2, 0.3], [`seed_${COLD}`]: [11, null], seed_max_rss_mb: [1024, 2048] } });
  const drawer = viewer(doc)("synthetic", { open: "exact_bimodal_2d", ess: COLD }).split('class="detail drawer"')[1].replaceAll("\u00a0", " ");
  assert.match(drawer, /<td class="edge-left">250 ms<\/td><td>12\.0 s<\/td><td>1\.50 min<\/td><td class="edge-left">1\.50 GB<\/td>/);
  assert.match(drawer, /<h3>Cold time to 400 ESS<\/h3>/);
  const seeds = drawer.split("<h3>Every run</h3>")[1].split("</table>")[0];
  assert.match(seeds, />To 400 ESS, warm<[\s\S]*<td>200 ms<\/td><td>11\.0 s<\/td><td>1\.00 GB<\/td>/);
  assert.match(seeds, /<td>300 ms<\/td><td><span role="img" title="Not recorded for this run"[^>]*>–<\/span><\/td><td>2\.00 GB<\/td>/);
  assert.deepEqual(runsOf(benchmarkRows(doc)[0].methods.nutpie).map((x) => x[COLD]), [11, null]);
});

test("the cost scales have round units and stay inside the plot", () => {
  const charts = runInNewContext("charts", viewerContext());
  const texts = (key, values) => Array.from(charts.scale(key, values).ticks, (t) => t.text.replace("\u00a0", " "));
  assert.deepEqual(texts(WARM, [0.02, 50]), ["10 ms", "100 ms", "1 s", "10 s", "1 min", "10 min"]);
  assert.deepEqual(texts(RSS, [100]), ["64 MB", "256 MB", "1 GB", "4 GB", "16 GB"]);
  const wide = charts.scale(WARM, [0.0005, 5000]);
  assert.ok(wide.x(0.0005) === 0 && wide.x(5000) === 100 && wide.x(1) > 0);
});

/* A sampler that says itself that a run did not converge, although R-hat looks fine. */
const denied = { seed_converged: [true, false], seed_max_rhat: [1.001, 1.002], median_max_rhat: 1.002 };
const rssCells = { numpyro: { ...denied, median_max_rss_mb: 40, seed_max_rss_mb: [40, 40], [WARM]: 0.1, [`seed_${WARM}`]: [0.1, 0.1] },
  nutpie: { seed_converged: [true, true], median_max_rss_mb: 800, seed_max_rss_mb: [800, 800], [WARM]: 3, [`seed_${WARM}`]: [3, 3] } };

test("an explicit seed_converged false excludes a sampler whatever its R-hat, in uploads and releases", () => {
  const published = structuredClone(bundle("v0.8.1"));
  const target = published.paper_evals.targets.find((t) => t.target === "exact_multimodal_4d");
  target.methods = Object.fromEntries([["numpyro", 40, false], ["nutpie", 800, true]].map(([id, rss, last]) => [id, {
    gate: true, min_ess: 100, apin: { bias_ess: 100, wall_s: 2, max_rhat: 1.002, rungs: "Standard×2", max_rss_mb: rss, [WARM]: rss / 100 },
    seeds: { status: ["ok", "ok"], time_s: [2, 2], max_rhat: [1.002, 1.002], divs: [0, 0], diag_clean: [true, true], converged: [true, last] } }]));
  for (const row of [benchmarkRows(upload010(rssCells))[0], benchmarkRows(published).find((r) => r.target === "exact_multimodal_4d" && r.suite === 0)]) {
    assert.equal(comparable(row.methods.numpyro, RSS), false);
    assert.equal(comparable(row.methods.nutpie, RSS), true);
    assert.equal(measure(row.methods.numpyro, RSS), 40);
    assert.equal(measure(row.methods.numpyro, WARM), null);
    for (const key of [RSS, WARM]) assert.deepEqual([...winners(row, key)], ["nutpie"]);
    assert.equal(standing([row], ["numpyro", "nutpie"], RSS)[0].id, "nutpie");
  }
});

test("suite plots and the drawer show excluded memory faintly and after compared readings", () => {
  const html = viewer(upload010({ ...rssCells, stanli: {} }))("synthetic", { ess: RSS, open: "exact_bimodal_2d" });
  const [suite, drawer] = html.split('class="detail drawer"');
  assert.match(suite, /class="mark peer off" title="NumPyro 40\.0\u00a0MB\. Some runs did not converge/);
  assert.match(suite, /class="mark peer" title="nutpie 800\u00a0MB"/);
  const order = [...drawer.split('class="plain metrics"')[1].split("</table>")[0].matchAll(/<th scope="row">([^<]+)/g)].map((x) => x[1]);
  assert.deepEqual(order, ["nutpie", "NumPyro", "Stanli"]);
  assert.match(drawer, /class="mark peer solo off" title="Some runs did not converge/);
  assert.match(drawer, /<span role="img" title="Some runs did not converge, so it is not compared" aria-label="40\.0\u00a0MB\. Some[^"]*">40\.0/);
});

test("each run gates its own times, explains its dashes and keeps its memory", () => {
  const cell = { status: { ok: 4 }, seed_max_rhat: [1.001, 1.2, 1.002, null], seed_converged: [true, null, false, null], seed_divs: [0, 0, 0, 0],
    seed_diag_clean: [true, false, true, null], [`seed_${WARM}`]: [1, 2, 3, 4], seed_max_rss_mb: [64, 65, 66, 67] };
  const doc = upload010({ nutpie: cell, stanli: { [`seed_${WARM}`]: undefined } });
  const runs = runsOf(benchmarkRows(doc)[0].methods.nutpie);
  assert.deepEqual(runs.map((x) => x[WARM]), [1, null, null, null]);
  assert.deepEqual(runs.map((x) => x[RSS]), [64, 65, 66, 67]);
  const stopped = runsOf({ status: ["ok", "timeout"], seeds: { status: ["ok", "timeout"], max_rhat: [1, 1], [WARM]: [1, 2], [RSS]: [5, 6] } });
  assert.deepEqual(stopped.map((x) => [x[WARM], x[RSS]]), [[1, 5], [null, 6]]);
  assert.equal(runCostGap(stopped[1], WARM), "This run did not finish");
  const pane = (run) => viewer(doc)("synthetic", { open: "exact_bimodal_2d", run }).split("<h3>Every run</h3>")[1].split("</table>")[0];
  assert.equal(pane("nutpie").match(/aria-label="This run did not converge, so there is no time to 400"/g).length, 2);
  assert.match(pane("nutpie"), /aria-label="No convergence diagnostic was recorded for this run"/);
  // The release records the columns, so a sampler without them keeps them, with a reason.
  assert.match(pane("stanli"), />To 400 ESS, warm<[\s\S]*>Peak memory<[\s\S]*aria-label="Not recorded for this run"/);
});

test("an unavailable option can be focused, names its reason and does nothing", () => {
  const data = bundle("v0.8.1"), ctx = viewerContext(data, benchmarkRows(data));
  runInNewContext("current = { data }; rows = dataset; render()", ctx);
  const main = ctx.document.getElementById("main"), html = main.innerHTML.split("</nav>")[1];
  assert.doesNotMatch(html.split("<h2>")[0], /<button[^>]* disabled/);
  const off = [...html.matchAll(/<button[^>]*aria-disabled="true" aria-describedby="([^"]+)"/g)].map((x) => x[1]);
  assert.ok(off.length >= 4 && new Set(off).size === off.length);
  for (const id of off) assert.match(html, new RegExp(`<span class="why" role="tooltip" id="${id}">[^<]+<`));
  const click = (disabled) => {
    const b = { dataset: { measure: "bias_ess" }, getAttribute: () => disabled, matches: () => false };
    ctx.document.querySelectorAll = () => []; ctx.document.querySelector = () => null; ctx.CSS = { escape: String };
    main.getBoundingClientRect = () => ({ top: 0 });
    main.onclick({ target: { closest: () => b } });
    return runInNewContext("s.ess", ctx);
  };
  assert.equal(click("true"), "bias_ess_per_s");
  assert.equal(click(null), "bias_ess");
});

test("an uploaded run takes the status of each seed from its cells, not from the counts", () => {
  const cell = { status: { ok: 2, timeout: 1 }, seed_max_rhat: [1.001, null, 1.002], seed_divs: [0, null, 0], seed_diag_clean: [true, null, true],
    [`seed_${WARM}`]: [1, null, 3], [`seed_${COLD}`]: [2, null, 4], seed_max_rss_mb: [64, 65, 66] };
  const clean = { status: { ok: 3 }, seed_max_rhat: [1, 1, 1], [`seed_${WARM}`]: [5, 6, 7] };
  const doc = upload010({ nutpie: clean, numpyro: cell });
  Object.assign(doc, { case_ids: ["exact_funnel_10d", "exact_bimodal_2d"], methods: ["nutpie", "numpyro"],
    cells_columns: ["cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined"] });
  doc.per_case.exact_funnel_10d = { nutpie: clean, numpyro: clean };
  // Blocks count (seed, case). Only seed 1 of the second case and method timed out, and the rows are shuffled.
  doc.cells = [4, 0, 3, 5, 1, 2].flatMap((block) => [1, 0].map((m) =>
    [`b${String(block).padStart(4, "0")}-m${m}`, block === 3 && m === 1 ? "timeout" : "ok", "Standard", 250, 2, 100, 0]));
  const runs = (d, method = "numpyro") => runsOf(benchmarkRows(d).find((r) => r.target === "exact_bimodal_2d").methods[method]);
  assert.deepEqual(runs(doc).map((x) => [x.status, x[WARM], x[COLD], x[RSS]]), [["ok", 1, 2, 64], ["timeout", null, null, 65], ["ok", 3, 4, 66]]);
  assert.deepEqual(runs(doc).map((x) => runCostGap(x, WARM)), [null, "This run did not finish", null]);
  assert.deepEqual(runs(doc, "nutpie").map((x) => x[WARM]), [5, 6, 7]);
  const seeds = viewer(doc)("synthetic", { open: "exact_bimodal_2d", run: "numpyro" }).split("<h3>Every run</h3>")[1].split("</table>")[0].split("<tbody>")[1].split("</tr>");
  assert.match(seeds[2], /<td>3\.00\u00a0s<\/td><td>4\.00\u00a0s<\/td>/);
  assert.match(seeds[1], /aria-label="This run did not finish"[\s\S]*<span class="alert">timeout</);
  // Without usable cells the counts still say how many runs finished.
  for (const cells of [undefined, [], doc.cells.slice(0, 3), [["odd", "ok"]]])
    assert.deepEqual(runs({ ...doc, cells }).map((x) => x.status).sort(), ["ok", "ok", "timeout"]);
});
