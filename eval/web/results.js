/* Release schema 3 + apin run.json adapter.
 * Count observed runs separately from model-level medians, and adapt
 * Numenomics/apin run.json records into the schema-3 viewer shape.
 * Lean bake-off releases (source_format "apin_sota_bakeoff") are completed to
 * the same shape here, so an unmeasured diagnostic is null, never a pass or a
 * fail. */
const EvalResults = (() => {
  const finiteNum = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  const posNum = (v) => {
    const n = finiteNum(v);
    return n !== null && n > 0 ? n : null;
  };

  const median = (vals) => {
    const clean = vals
      .filter((v) => v !== null && v !== undefined && Number.isFinite(v))
      .sort((a, b) => a - b);
    if (!clean.length) return null;
    const mid = clean.length >> 1;
    return clean.length % 2 ? clean[mid] : (clean[mid - 1] + clean[mid]) / 2;
  };

  const BAKEOFF_FORMAT = "apin_sota_bakeoff";

  const companions = ["prism_sbi", "pfn_ppd", "cascade_versions", "reactive_retry"];

  // Only a published release gets a reader. Local JSON never initiates a request,
  // even if it contains filenames alongside (or instead of) inline results.
  async function readRelease(text, readCompanion) {
    const data = JSON.parse(text);
    if (data?.schema === 3 && readCompanion) {
      await Promise.all(companions.map(async (key) => {
        const name = data[key + "_file"];
        if (data[key] == null && name) data[key] = JSON.parse(await readCompanion(name));
      }));
    }
    return data;
  }

  function serializeBundle(data) {
    const copy = { ...data };
    for (const key of companions) {
      if (copy[key] != null) delete copy[key + "_file"];
    }
    return JSON.stringify(copy);
  }

  function laneName(lane, data = {}) {
    if (!lane?.startsWith("gpu-")) return lane;
    const p = data.provenance;
    const device = data.gpu?.nvidia_smi || p?.gpu?.nvidia_smi || p?.host?.gpu_model || data.nvidia_smi;
    const match = /RTX \d+(?: Ti)?(?: SUPER)?|Tesla T4|NVIDIA (?:A|H|L)\d+\w*/i.exec(device || data.hardware);
    return match?.[0] || (device && String(device).split(",")[0]) || lane;
  }

  function lanesFor(rows, suite) {
    return [...new Set(rows.filter((r) => r.suite === suite).map((r) => r.lane))]
      .sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  }

  function peerRule(budget, rows = []) {
    const cap = finiteNum(budget?.peer_max_evals);
    if (cap === 0) {
      const uncappedOwn = finiteNum(budget?.max_evaluations) === 0;
      const noTimeouts = finiteNum(budget?.max_seconds) === 0 && finiteNum(budget?.peer_timeout_seconds) === 0;
      return uncappedOwn && noTimeouts ? "Default schedules" : "Package-default peers";
    }
    if (!(cap > 0)) return "Peer budget unreported";
    // A configured cap alone says nothing about CmdStan or JAX. Check every
    // recorded peer and seed, since a median can mask an over-budget run.
    const peers = rows.flatMap((r) => Object.entries(r.methods)).filter(([id]) => id !== "numenomics" && !id.startsWith("cascade_v06"));
    if (peers.some(([id, m]) => !["nutpie", "walnutpie"].includes(id) ||
      m?.evals > cap || m?.seeds?.evals?.some((n) => n > cap))) return "Peer cap not universal";
    if (!peers.length || peers.some(([, m]) => m?.evals_source !== "meter" || !posNum(m.evals) ||
      !m.seeds?.evals?.length || m.seeds.evals.some((n) => !posNum(n)))) return "Peer cap unverified";
    return cap === budget.max_evaluations && budget.max_seconds > 0 && budget.max_seconds === budget.peer_timeout_seconds
      ? "Equal-budget peers" : "Metered peers";
  }

  function isApinRecord(obj) {
    return Boolean(
      obj &&
      typeof obj === "object" &&
      !Array.isArray(obj) &&
      obj.schema !== 3 &&
      typeof obj.method === "string" &&
      obj.method.trim() &&
      (typeof obj.arena === "string" || typeof obj.output_contract === "string"),
    );
  }

  function extractApinRecords(data) {
    if (Array.isArray(data) && data.length > 0 && data.every(isApinRecord)) return data;
    if (isApinRecord(data)) return [data];
    if (data && typeof data === "object" && data.schema !== 3) {
      const list = data.records ?? data.submissions ?? data.runs;
      if (Array.isArray(list) && list.length > 0 && list.every(isApinRecord)) return list;
    }
    throw new Error(
      "Expected an apin run.json record, array of records, or { records | submissions | runs } envelope",
    );
  }

  function isApinRunPayload(data) {
    if (data?.schema === "apin.run.v1") return !!data.per_case;
    try {
      return extractApinRecords(data).length > 0;
    } catch {
      return false;
    }
  }

  // Per-seed arrays of one cell: every diagnostic, null where a seed has none.
  function seedsFromArrays(s) {
    const n = s.status.length;
    const numArr = (key) => Array.from({ length: n }, (_, i) => finiteNum(s[key]?.[i]));
    return {
      seed: Array.from({ length: n }, (_, i) => (Number.isInteger(s.seed?.[i]) ? s.seed[i] : i)),
      status: s.status.map((st) => (typeof st === "string" ? st : "unverified")),
      time_s: numArr("time_s"),
      evals: Array.from({ length: n }, (_, i) => posNum(s.evals?.[i])),
      divs: numArr("divs"),
      max_rhat: numArr("max_rhat"),
      min_ess: numArr("min_ess"),
      ess_per_s: numArr("ess_per_s"),
      mean_err: numArr("mean_err"),
      sd_err: numArr("sd_err"),
      sliced_w1: numArr("sliced_w1"),
      ess_per_kgrad: numArr("ess_per_kgrad"),
    };
  }

  // One recorded run: the same arrays, of length one.
  function seedsFromRecord(rec, metrics) {
    const timeS = finiteNum(rec.wall_s_median ?? rec.claimed_wall_s ?? metrics.time_s ?? metrics.wall_s);
    const evals = posNum(rec.evals_median ?? metrics.evals ?? metrics.evals_median);
    const minEss = finiteNum(metrics.min_ess ?? metrics.bulk_min_ess);
    const essPerS =
      finiteNum(metrics.ess_per_s) ??
      (minEss !== null && timeS !== null && timeS > 0 ? minEss / timeS : null);
    const essPerKgrad =
      finiteNum(metrics.ess_per_kgrad) ??
      (minEss !== null && evals !== null && evals > 0 ? minEss / (evals / 1000) : null);
    const rawStatus = metrics.status ?? rec.status;
    const status =
      typeof rawStatus === "string"
        ? rawStatus
        : (rec.primary_score !== undefined && rec.primary_score !== null) ||
            (rec.s_standard !== undefined && rec.s_standard !== null)
          ? "ok"
          : "unverified";
    const rawSeed = rec.seed ?? metrics.seed;
    const seedVal = Number.isInteger(rawSeed) ? rawSeed : 0;
    return {
      seed: [seedVal],
      status: [status],
      time_s: [timeS],
      evals: [evals],
      divs: [finiteNum(metrics.divs ?? metrics.n_divergences)],
      max_rhat: [finiteNum(metrics.max_rhat)],
      min_ess: [minEss],
      ess_per_s: [essPerS],
      mean_err: [finiteNum(metrics.mean_err ?? metrics.mean_err_max)],
      sd_err: [finiteNum(metrics.sd_err ?? metrics.sd_err_max)],
      sliced_w1: [finiteNum(metrics.sliced_w1)],
      ess_per_kgrad: [essPerKgrad],
    };
  }

  // Count observed runs separately from the medians of their diagnostics. A
  // gate needs both R-hat and divergences; without either it is null.
  function convergence(maxRhat, divs) {
    return maxRhat !== null && divs !== null ? maxRhat <= 1.01 && divs === 0 : null;
  }

  function summarizeSeeds(seeds) {
    const n = seeds.status.length;
    const okCount = seeds.status.filter((x) => x === "ok").length;
    const timeoutCount = seeds.status.filter((x) => x === "timeout").length;
    const incompleteCount = seeds.status.filter((x) => x === "incomplete").length;
    const unverifiedCount = seeds.status.filter((x) => x === "unverified").length;
    const status =
      timeoutCount === n
        ? "timeout"
        : okCount === n
          ? "ok"
          : unverifiedCount === n || (okCount + unverifiedCount === n && unverifiedCount > 0)
            ? "unverified"
            : "incomplete";

    const maxRhat = median(seeds.max_rhat);
    const divs = median(seeds.divs);
    const ran = seeds.status.filter((x) => x !== "timeout").length;
    return {
      n,
      ok_count: okCount,
      timeout_count: timeoutCount,
      incomplete_count: incompleteCount,
      unverified_count: unverifiedCount,
      status,
      seeds,
      time_s: median(seeds.time_s),
      evals: median(seeds.evals),
      divs,
      max_rhat: maxRhat,
      min_ess: median(seeds.min_ess),
      ess_per_s: median(seeds.ess_per_s),
      mean_err: median(seeds.mean_err),
      sd_err: median(seeds.sd_err),
      sliced_w1: median(seeds.sliced_w1),
      ess_per_kgrad: median(seeds.ess_per_kgrad),
      rhat_ok: seeds.max_rhat.filter((v) => v !== null && v <= 1.01).length,
      div_free: seeds.divs.filter((v) => v === 0).length,
      ran,
      gate: convergence(maxRhat, divs),
    };
  }

  function buildSeedCell(rec, metrics) {
    const s =
      metrics.seeds && typeof metrics.seeds === "object" && Array.isArray(metrics.seeds.status)
        ? metrics.seeds
        : null;
    return {
      ...summarizeSeeds(s ? seedsFromArrays(s) : seedsFromRecord(rec, metrics)),
      apin: {
        id: rec.id ?? null,
        arena: rec.arena ?? null,
        output_contract: rec.output_contract ?? null,
        access_contract: rec.access_contract ?? null,
        workload: rec.workload ?? null,
        hardware_profile: rec.hardware_profile ?? null,
        primary_score: finiteNum(rec.primary_score ?? rec.claimed_primary_score ?? rec.s_standard),
        s_exploratory: finiteNum(rec.s_exploratory),
        s_standard: finiteNum(rec.s_standard),
        s_precision: finiteNum(rec.s_precision),
        method_summary: typeof rec.method_summary === "string" ? rec.method_summary : null,
      },
      _apin_scores: {
        primary_score: [finiteNum(rec.primary_score ?? rec.claimed_primary_score ?? rec.s_standard)],
        s_exploratory: [finiteNum(rec.s_exploratory)],
        s_standard: [finiteNum(rec.s_standard)],
        s_precision: [finiteNum(rec.s_precision)],
      },
    };
  }

  function mergeSeedArrays(a, b) {
    const keys = [
      "seed",
      "status",
      "time_s",
      "evals",
      "divs",
      "max_rhat",
      "min_ess",
      "ess_per_s",
      "mean_err",
      "sd_err",
      "sliced_w1",
      "ess_per_kgrad",
    ];
    const out = {};
    for (const k of keys) {
      out[k] = [...(a[k] || []), ...(b[k] || [])];
    }
    return out;
  }

  function mergeSeedCells(prev, next) {
    const mergedSeeds = mergeSeedArrays(prev.seeds, next.seeds);
    const scoreKeys = ["primary_score", "s_exploratory", "s_standard", "s_precision"];
    const mergedScores = {};
    const summarizedScores = {};
    for (const k of scoreKeys) {
      mergedScores[k] = [...(prev._apin_scores?.[k] || [prev.apin[k]]), ...(next._apin_scores?.[k] || [next.apin[k]])];
      summarizedScores[k] = median(mergedScores[k]);
    }
    return {
      ...summarizeSeeds(mergedSeeds),
      apin: {
        ...prev.apin,
        ...Object.fromEntries(Object.entries(next.apin).filter(([, v]) => v !== null && v !== undefined)),
        ...summarizedScores,
      },
      _apin_scores: mergedScores,
    };
  }

  function adaptApinRunRecords(input, opts = {}) {
    const records = extractApinRecords(input);
    const targetMap = new Map();
    const suites = [];
    const suiteCounts = {};
    const methods = [];
    const hwProfiles = new Set();
    let maxSeeds = 1;

    const distinctHw = new Set(
      records.map((r) => (typeof r.hardware_profile === "string" ? r.hardware_profile.trim() : "")).filter(Boolean),
    );
    const multiHw = distinctHw.size > 1;

    for (const rec of records) {
      const metrics =
        rec.metrics && typeof rec.metrics === "object"
          ? rec.metrics
          : rec.claimed_metrics && typeof rec.claimed_metrics === "object"
            ? rec.claimed_metrics
            : {};
      const hw = typeof rec.hardware_profile === "string" ? rec.hardware_profile.trim() : "";
      const baseSuite = rec.suite || rec.arena || "apin";
      const suite = multiHw && hw ? `${hw}/${baseSuite}` : baseSuite;
      const arena = rec.arena || "posterior";
      const targetName =
        metrics.target ||
        rec.target ||
        `${arena}:${baseSuite} (${rec.output_contract || "distribution"}, ${rec.access_contract || "blackbox"}, ${rec.workload || "single"})`;
      const dim = finiteNum(metrics.dim ?? rec.dim) ?? 0;
      const lockedOod = Boolean(rec.locked_ood ?? metrics.locked_ood ?? baseSuite === "ood_heldout");
      const key = `${hw}\0${baseSuite}\0${targetName}`;

      const targetLabel = multiHw && hw ? `${targetName} (${hw})` : targetName;
      if (!targetMap.has(key)) {
        targetMap.set(key, {
          suite,
          target: targetLabel,
          dim,
          locked_ood: lockedOod,
          methods: Object.create(null),
          rel: {},
        });
        if (!suites.includes(suite)) suites.push(suite);
        suiteCounts[suite] = (suiteCounts[suite] || 0) + 1;
      }

      const entry = targetMap.get(key);
      if (dim > 0 && entry.dim === 0) entry.dim = dim;
      const cell = buildSeedCell(rec, metrics);
      const merged = entry.methods[rec.method] ? mergeSeedCells(entry.methods[rec.method], cell) : cell;
      entry.methods[rec.method] = merged;
      if (merged.n > maxSeeds) maxSeeds = merged.n;
      if (!methods.includes(rec.method)) methods.push(rec.method);
      if (hw) {
        hwProfiles.add(hw);
      }
    }

    const targets = [...targetMap.values()].map((t) => ({
      ...t,
      methods: Object.fromEntries(
        Object.entries(t.methods).map(([m, cell]) => {
          const { _apin_scores: _, ...clean } = cell;
          return [m, clean];
        }),
      ),
    }));
    const nOod = targets.filter((t) => t.locked_ood).length;
    const hwText = hwProfiles.size ? [...hwProfiles].join(", ") : "apin";
    const first = records[0];
    const rev = opts.rev || (records.length === 1 && first.id ? String(first.id) : "apin-run");
    const date = opts.date || (typeof first.created_at === "string" ? first.created_at.slice(0, 10) : "apin");

    return {
      schema: 3,
      rev,
      label: opts.label || `apin run.json (${records.length} record${records.length === 1 ? "" : "s"})`,
      date,
      hardware: hwText,
      hardware_badge: `apin · ${hwText}`,
      source_format: "apin_run_json",
      summary: [],
      paper_evals: {
        n_targets: targets.length,
        n_ood_targets: nOod,
        n_seeds: maxSeeds,
        suites,
        suite_counts: suiteCounts,
        methods,
        targets,
      },
      highd: {
        n_targets: 0,
        n_seeds: 0,
        vnext_converged: 0,
        gate: { vnext: 0, v02: 0 },
        targets: [],
      },
      friends: {
        n_classical: 0,
        n_nn: 0,
        classical_models: [],
        classical: [],
        nn_datasets: [],
        nn_bnn: [],
      },
      atlas: {
        n_targets: 0,
        n_seeds: 0,
        n_baseline_methods: 0,
        oracle_methods: [],
        methods: [],
        baseline_methods: [],
        targets: [],
        per_target: {},
        cells: {},
        wins: {},
      },
    };
  }

  // A bake-off cell stores its per-seed records and observed values. Complete
  // it: counts and medians from the seeds, R-hat and divergences null where the
  // lanes did not record them, and the headline Bias-ESS first in its context.
  function completeBakeoffCell(cell, defaultNDraws = 1000) {
    const { seeds = { status: [] }, apin, ...rest } = cell;
    const out = { ...rest, ...summarizeSeeds(seedsFromArrays(seeds)) };
    if (out.seeds.evals.every((v) => v === null)) delete out.seeds.evals;
    // A reported case-level value is kept even when its seeds are not on record.
    for (const key of ["time_s", "max_rhat", "divs", "min_ess"]) {
      out[key] = finiteNum(cell[key]) ?? out[key];
    }
    const divsUnreported = Boolean(cell.divs_unreported || apin?.divs_unreported);
    if (divsUnreported) out.divs_unreported = true;
    out.gate = divsUnreported
      ? (cell.diag_clean === false ? false : null)
      : (cell.diag_clean ?? convergence(out.max_rhat, out.divs));
    out.evals = posNum(apin?.evals) ?? posNum(cell.evals) ?? out.evals;
    for (const key of ["n_rel", "diag_clean", "rung", "bias_ess", "pareto_k", "kish_ess",
      "min_ess_bulk", "min_ess_tail", "compile_s", "ebfmi", "reliability", "referee",
      "time_to_400_min_ess_warm_s", "time_to_400_min_ess_cold_s", "max_rss_mb", "converged"])
      if (seeds[key]) out.seeds[key] = seeds[key];
    if (seeds.diag_clean) out.gate = diagnosticGate(seeds.diag_clean, divsUnreported);
    if (apin?.wall_s != null) out.time_s = apin.wall_s;
    const bias = finiteNum(apin?.bias_ess) ?? out.min_ess;
    const nDraws = posNum(apin?.n_draws ?? cell.n_draws) ?? defaultNDraws;
    const sampleS = finiteNum(apin?.sample_s ?? apin?.sampling_s);
    const totalS = finiteNum(apin?.total_s);
    out.apin = {
      ...apin,
      ...(nDraws !== 1000 && { n_draws: nDraws }),
      ...(sampleS !== null && { sample_s: sampleS }),
      ...(totalS !== null && { total_s: totalS }),
      ...(cell.status && { status: cell.status }),
      ...(cell.timeout_count > 0 && { timeout_count: cell.timeout_count }),
      bias_ess: bias,
      evals: out.evals,
      bias_ess_per_1k_evals: out.evals && bias != null ? (bias * 1000) / out.evals : null,
      max_rhat: out.max_rhat,
      divs: out.divs,
      gate: out.gate,
      seeds: out.seeds,
    };
    return out;
  }

  function completeBakeoffRelease(data) {
    const prov = data.provenance ?? {};
    const fallbackDraws = posNum(prov.iid_sizes?.Precision) ?? 1000;
    const drawsForSuite = (suite) => {
      const lane = suite?.split("/")[0];
      return posNum(prov.budget?.[lane]?.n_draws) ?? fallbackDraws;
    };
    const appliedSuite = prov.sources?.find((x) => x.suite?.endsWith("/applied"))?.suite;
    const appliedDraws = drawsForSuite(appliedSuite);
    return {
      ...data,
      paper_evals: data.paper_evals && {
        ...data.paper_evals,
        targets: data.paper_evals.targets.map((t) => ({
          ...t,
          methods: Object.fromEntries(
            Object.entries(t.methods).map(([m, c]) => [m, completeBakeoffCell(c, drawsForSuite(t.suite))]),
          ),
        })),
      },
      friends: data.friends && {
        ...data.friends,
        classical: (data.friends.classical || []).map((c) => completeBakeoffCell(c, appliedDraws)),
        bnn_posterior: (data.friends.bnn_posterior || []).map((c) => completeBakeoffCell(c, appliedDraws)),
      },
      ...(data.reactive_retry?.targets && {
        reactive_retry: {
          ...data.reactive_retry,
          targets: data.reactive_retry.targets.map((t) => ({
            ...t,
            methods: Object.fromEntries(
              Object.entries(t.methods).map(([m, c]) => [
                m,
                completeBakeoffCell(c, posNum(data.reactive_retry.n_draws) ?? drawsForSuite(t.suite)),
              ]),
            ),
          })),
        },
      }),
    };
  }

  function normalizeRelease(data, opts = {}) {
    if (data && typeof data === "object" && !Array.isArray(data) && data.schema === 3) {
      return data.source_format === BAKEOFF_FORMAT ? completeBakeoffRelease(data) : data;
    }
    if (data?.schema === "apin.run.v1") return adaptBakeoff(data);
    if (isApinRunPayload(data)) {
      return adaptApinRunRecords(data, opts);
    }
    throw new Error("Unsupported benchmark JSON: expected schema 3 release or apin run.json record(s)");
  }

  // Preserve the wire IDs. Only the displayed name changes.
  const engineNames = new Map(
    Object.entries({
      numenomics: "Cascade",
      numenomics_gpu_t4: "Cascade",
      cascade_v06_blackbox: "Cascade (black-box)",
      cascade_v06_whitebox: "Cascade (white-box)",
      nutpie: "nutpie",
      nutpie_low_rank: "nutpie (low-rank)",
      walnutpie: "walnutpie",
      cmdstan_diag_e: "CmdStan diag",
      cmdstan_dense_e: "CmdStan dense",
      stanli: "Stanli",
      pathfinder: "Pathfinder",
      cmdstan_pathfinder: "Pathfinder",
      numpyro: "NumPyro",
      blackjax_nuts: "BlackJAX NUTS",
      blackjax_smc: "BlackJAX SMC",
      blackjax_nuts_t4: "BlackJAX NUTS",
      pymc_nutpie: "PyMC nutpie",
      pymc_nutpie_low_rank: "PyMC nutpie (low-rank)",
      nutpie_retry: "nutpie (retry)",
      nutpie_low_rank_retry: "nutpie low-rank (retry)",
      cmdstan_diag_e_retry: "CmdStan diag (retry)",
      cmdstan_dense_e_retry: "CmdStan dense (retry)",
      numpyro_retry: "NumPyro (retry)",
      blackjax_nuts_retry: "BlackJAX NUTS (retry)",
      pymc_nutpie_retry: "PyMC nutpie (retry)",
      pymc_nutpie_low_rank_retry: "PyMC nutpie low-rank (retry)",
      wiese_nuts: "NUTS, 1,274 chains",
      wiese_single_chain: "NUTS, one chain",
      izmailov_hmc: "Long HMC",
      map_ensemble: "Ensemble",
      prism: "Prism",
      prism_raw: "Prism raw",
      bf_flow_matching: "BF Flow",
      bf_coupling_spline: "BF Spline",
      bf_coupling_spline_oracle_polished: "BF Spline+",
      bf_coupling_affine: "BF Affine",
      bf_coupling_affine_oracle_polished: "BF Affine+",
      bf_diffusion: "BF Diff",
      bf_consistency: "BF Consist",
      sbi_npe_nsf: "sbi NPE",
      sbi_npe_nsf_oracle_polished: "sbi NPE+",
      sbi_fmpe: "sbi FMPE",
      sbi_npse: "sbi NPSE",
      sbi_simformer: "Simformer",
      aegis_repaired_static_mask: "Aegis JAX",
      aegis_repaired_static_mask_oracle_polished: "Aegis+",
      amortized_npe: "Ridge Gaussian",
      amortized_npe_oracle_polished: "Ridge Gaussian+",
      cascade_repeated: "Cascade, repeated",
      frozen_bank_abc: "kNN ABC",
      prior_only_control: "Prior control",
      NumenomicsPFN: "PFN v2",
      NumenomicsPFNAuto: "PFN Auto",
      NumenomicsPFNDyadic: "PFN Dyadic",
      PriorLabsTabPFNV2: "TabPFN v2",
      PriorLabsTabPFNBalanced: "TabPFN Bal",
      EpICL: "EpICL",
      EpiCopula: "EpICL Cop",
      NGBoost: "NGBoost",
      NumPyHMC: "NumPy HMC",
      ConjugateRidge: "Conj Ridge",
      ExactBayesOracle: "Bayes Oracle",
      EmpiricalBayes: "Emp Bayes",
      Laplace: "Laplace",
      DiagonalPFN: "Diag PFN",
      BalancedCoupling: "Bal PFN",
    }),
  );
  // A run file may append the worker path, as in "numenomics_whitebox:/path".
  const canonical = (id) => {
    const base = /^numenomics(?:_(?:white|black)box)?(?=:|$)/.exec(id)?.[0];
    return base === "numenomics_blackbox" ? "cascade_v06_blackbox" : base ? "numenomics" : id;
  };
  const contractOf = (id, a) => a.access_contract ?? a.diagnostics?.access_contract ??
    /^numenomics_(whitebox|blackbox)/.exec(id)?.[1];
  const engineName = (id) => engineNames.get(canonical(id)) ?? id;

  // Per-run equivalence sizes for N kept draws (default N = 1,000; N = 4,000 for 4x1,000 schedules).
  function iidSizesFor(nDraws = 1000) {
    const raw = finiteNum(nDraws);
    const n = raw !== null && raw >= 32 ? Math.floor(raw) : 1000;
    return {
      Precision: n,
      Standard: Math.max(32, Math.floor(n / 4)),
      Intermediate: Math.max(16, Math.floor(n / 16)),
      Exploratory: Math.max(8, Math.floor(n / 64)),
      none: 0,
      Fail: 0,
    };
  }
  const iidSize = (rung, nDraws) => iidSizesFor(typeof nDraws === "number" && nDraws >= 32 ? nDraws : 1000)[rung] ?? 0;
  const cellSizes = (cell) => iidSizesFor(posNum(cell?.n_draws) ?? 1000);
  function equivalents(cell) {
    const nDraws = posNum(cell?.n_draws) ?? 1000;
    const counts =
      typeof cell?.rungs === "string"
        ? cell.rungs.split("+").map((part) => part.split("×"))
        : Object.entries(cell?.rungs ?? {});
    return counts
      .filter(([, count]) => Number(count) > 0)
      .map(([name, count]) => [iidSize(name, nDraws), Number(count)])
      .sort((a, b) => b[0] - a[0]);
  }
  function iidLabel(cell) {
    return (
      equivalents(cell)
        .map(([n, count]) => (n ? "iid@" + n : "Fail") + (count > 1 ? " ×" + count : ""))
        .join(" · ") || "–"
    );
  }
  const weakest = (cell) => equivalents(cell).at(-1)?.[0] ?? null;
  const lower = [
    "wall_s",
    "compile_s",
    "warmup_s",
    "sample_s",
    "sampling_s",
    "total_s",
    "mean_std_risk",
    "mean_nll",
    "brier",
    "ece",
    "rmse",
    "tv",
    "mean_err",
    "spread_err",
    "tail_err",
    "asinh_mmd",
    "max_split_rhat",
    "max_rhat",
    "divs",
    "total_wall_k1000_s",
    "energy_score",
    "infer_ms",
    "train_s",
    "ref_c2st",
    "sbc_ks_stat",
    "joint_nll",
    "marginal_crps",
    "marginal_nll",
    "decision_crps",
    "excess_nll",
    "time_to_400_min_ess_warm_s",
    "time_to_400_min_ess_cold_s",
    "time_to_400_bias_ess_s",
    "max_rss_mb",
  ];
  // What a sampler costs, recorded from v0.10.0 on. Zero is never a cost, and there is no time to
  // 400 ESS unless every run converged. Memory is a plain reading, so it is kept but not compared.
  const timesTo400 = ["time_to_400_min_ess_warm_s", "time_to_400_min_ess_cold_s", "time_to_400_bias_ess_s"];
  const costs = [...timesTo400, "max_rss_mb"];
  // One run that failed, or that says itself that it did not converge, is enough, whatever its R-hat.
  const unconverged = (m) => m?.converged === false || finiteNum(m?.max_rhat) > RHAT.clean || runsOf(m).some((run) => !run.settled);
  const comparable = (m, key) => key !== "max_rss_mb" || !unconverged(m);
  const measure = (cell, key) =>
    key === "iid" ? weakest(cell)
      : costs.includes(key) ? (timesTo400.includes(key) && unconverged(cell) ? null : posNum(cell?.[key]))
      : finiteNum(cell?.predictive?.[key] ?? cell?.[key]);
  /* Why one run has no value for a cost, in words. Null when it has one. A time needs that run to
   * finish and converge. Memory is read from every run. */
  function runCostGap(run, key) {
    if (run[key] != null) return null;
    if (timesTo400.includes(key)) {
      if (run.status !== "ok") return "This run did not finish";
      if (!run.settled) return "This run did not converge, so there is no time to 400";
      if (!run.evidence) return "No convergence diagnostic was recorded for this run";
    }
    return "Not recorded for this run";
  }
  // Why a cost has no value, in words. Null when it has one.
  function costGap(m, key) {
    if (outcome(m) === "ok" && measure(m, key) !== null) return null;
    if (m?.[key] === undefined) return "Not recorded. Releases before v0.10.0 do not have it";
    if (outcome(m) !== "ok") return "Some runs did not finish";
    if (key === "max_rss_mb") return "Not recorded";
    return unconverged(m) ? "Some runs did not converge, so there is no time to 400"
      : "No time to 400: every run must converge with a positive ESS";
  }
  const isGpu = (m) => m.gpu || typeof m.ok === "string" ||
    (m.rungs == null && m.reliability == null && m.s_exploratory != null);

  // Execution evidence is separate from posterior accuracy and self-diagnostics.
  function outcome(m, key) {
    if (!m || ["unavailable", "unsupported", "skipped"].includes(m.status)) return "missing";
    const statuses = m.seeds?.status ?? [m.status].flat().filter(Boolean);
    if (statuses.length && statuses.every((x) => x === "unavailable" || x === "unsupported")) return "missing";
    // Some historical Friends files retained predictions from a completed seed
    // even though the joint posterior score could not be computed.
    if (key && finiteNum(m.predictive?.[key]) != null && statuses.includes("ok") &&
        statuses.some((x) => x !== "ok")) return "ok";
    if (m.abstain || ["abstain", "error", "timeout"].includes(m.reliability) || ["invalid", "abstain"].includes(m.worst_group)
        || m.timeout_count > 0 || statuses.some((x) => x !== "ok")) return "incomplete";
    if (typeof m.ok === "string") {
      const match = /^(\d+)\/(\d+)$/.exec(m.ok);
      if (!match || +match[1] !== +match[2] || !+match[2]) return "incomplete";
    }
    return key && measure(m, key) == null ? "missing" : "ok";
  }
  const outcomeLabels = { ok: "Completed", incomplete: "Incomplete (legacy)", missing: "—" };
  function diagnosticGate(values, divsUnreported = false) {
    if (divsUnreported) return values.some((x) => x === false) ? false : null;
    const measured = values.filter((x) => typeof x === "boolean");
    return measured.length ? measured.every(Boolean) : null;
  }
  function wilson(k, n) {
    if (!n) return null;
    const z = 1.96, p = k / n, d = n + z ** 2;
    const center = k + z ** 2 / 2, half = z * Math.sqrt(n * p * (1 - p) + z ** 2 / 4);
    return { k, n, rate: p, low: Math.max(0, (center - half) / d), high: Math.min(1, (center + half) / d) };
  }
  function diagnosticHealth(cells) {
    let runs = 0, clean = 0, warnings = 0, unwarned = 0;
    for (const m of cells) {
      // Never match a histogram of rungs to ordered diagnostics in a legacy archive.
      const seeds = m?.seeds?.diag_clean !== undefined ? m.seeds : m;
      if (seeds?.diag_clean === undefined) continue;
      const divsUnrep = Boolean(m?.divs_unreported || m?.apin?.divs_unreported);
      const flags = [seeds.diag_clean].flat();
      for (const [i, flag] of flags.entries()) {
        runs++;
        if (flag === false) warnings++;
        // Never credit a run as divergence-free "clean" when divergences are unreported.
        if (divsUnrep || flag !== true) continue;
        clean++;
        const at = (key) => Array.isArray(seeds[key]) ? seeds[key][i] : seeds[key];
        const rung = at("rung");
        const bias = finiteNum(at("bias_ess")) ?? finiteNum(m.bias_ess);
        const iid = finiteNum(at("iid")) ?? (rung != null ? iidSize(rung, m.n_draws) : null);
        if ((iid != null && iid < cellSizes(m).Exploratory)
            || (rung == null && flags.length === 1 && weakest(m) === 0)
            || (bias != null && bias <= 2)) unwarned++;
      }
    }
    return { runs, clean, warnings, unwarned, all: wilson(unwarned, runs), amongClean: wilson(unwarned, clean) };
  }

  // The limits this report uses for R-hat: the usual strict one and the one behind "clean".
  const RHAT = { strict: 1.01, clean: 1.05 };
  const unreported = (m) => Boolean(m?.divs_unreported || m?.apin?.divs_unreported);
  // Referee sizes as readers meet them. A run below Standard but above nothing is suspect.
  const tiers = { Precision: "Precision", Standard: "Standard", Intermediate: "Suspect", Exploratory: "Suspect", none: "Failed", Fail: "Failed" };
  const tierOf = (rung) => tiers[rung] ?? "Not scored";

  /* Every recorded run of one cell, with null where the release has no value.
   * `state` is what the diagnostics say: "far" did not converge, "near" converged with some
   * divergences, "clean" passed, and "partial" converged but reports no divergences at all. */
  function runsOf(m) {
    const seeds = m?.seeds;
    if (!seeds || Array.isArray(seeds)) return [];
    const lists = Object.values(seeds).filter(Array.isArray);
    const statuses = Array.isArray(seeds.status) ? seeds.status : [m.status].flat();
    return Array.from({ length: Math.max(0, ...lists.map((x) => x.length)) }, (_, i) => {
      const at = (key) => (Array.isArray(seeds[key]) ? seeds[key][i] ?? null : null);
      const [rhat, divs, pareto, clean] = [finiteNum(at("max_rhat")), finiteNum(at("divs")), finiteNum(at("pareto_k")), at("diag_clean")];
      const rung = at("rung"), bias = finiteNum(at("bias_ess"));
      const wall = finiteNum(at("time_s")) ?? finiteNum(at("wall_s"));
      const rate = (key) => { const x = finiteNum(at(key)); return x != null && wall > 0 ? x / wall : null; };
      const ok = ["ok", "unverified"].includes(statuses[i] ?? "ok");
      const far = rhat != null ? rhat > RHAT.clean : clean === false && !(divs > 0);
      const said = at("converged");
      const settled = ok && !far && said !== false, evidence = rhat != null || said === true;
      const time = (key) => (settled && evidence && (statuses[i] ?? "ok") === "ok" ? posNum(at(key)) : null);
      const state = !ok ? "failed" : far ? "far" : divs > 0 || clean === false ? "near"
        : clean === true && !unreported(m) ? "clean" : rhat != null ? "partial" : null;
      const silent = state === "clean" && ((rung != null && iidSize(rung, m.n_draws) < cellSizes(m).Exploratory) || (bias != null && bias <= 2));
      return {
        seed: at("seed") ?? i, status: statuses[i] ?? "ok", ok, rhat, divs, pareto, clean, rung, bias, wall, state,
        tier: tierOf(rung), n: rung == null ? null : iidSize(rung, m.n_draws),
        bulk: finiteNum(at("min_ess_bulk")), tail: finiteNum(at("min_ess_tail")),
        bulkRate: rate("min_ess_bulk"), tailRate: rate("min_ess_tail"), biasRate: rate("bias_ess"),
        settled, evidence, max_rss_mb: posNum(at("max_rss_mb")),
        time_to_400_min_ess_warm_s: time("time_to_400_min_ess_warm_s"), time_to_400_min_ess_cold_s: time("time_to_400_min_ess_cold_s"),
        compile: finiteNum(at("compile_s")), ebfmi: finiteNum(at("ebfmi")), kish: finiteNum(at("kish_ess")), referee: at("referee"),
        flag: silent ? "silent_fail" : state === "clean" ? "clean" : ["far", "near", "failed"].includes(state) ? "flagged" : null,
      };
    });
  }

  /* The separate questions behind "did it work?", each as k of the n runs that answer it.
   * Convergence, divergences and accuracy never share one fraction. An unfinished run answers
   * no to all of them. */
  function breakdown(cells) {
    const present = cells.filter((m) => outcome(m) !== "missing");
    const runs = present.flatMap(runsOf);
    const count = (key, pass) => {
      if (runs.every((x) => x[key] == null)) return { k: 0, n: 0 };
      const seen = runs.filter((x) => x[key] != null || !x.ok);
      return { k: seen.filter((x) => x.ok && pass(x[key])).length, n: seen.length };
    };
    const rhats = runs.map((x) => x.rhat).filter((x) => x != null);
    const divs = runs.map((x) => x.divs).filter((x) => x != null);
    const state = !runs.length ? null : ["failed", "far", "near", "partial", "clean"].find((x) => runs.some((run) => run.state === x)) ?? null;
    const converged = count("rhat", (x) => x <= RHAT.clean);
    const verdicts = cleanRuns(present), stopped = runs.filter((x) => !x.ok && x.clean == null).length;
    const clean = { k: verdicts.k, n: verdicts.n && verdicts.n + stopped }, { warnings } = diagnosticHealth(present);
    return {
      runs: runs.length, state,
      completed: { k: runs.filter((x) => x.ok).length, n: runs.length },
      strict: count("rhat", (x) => x <= RHAT.strict),
      converged,
      // One fraction for a small cell: convergence, or the release's own verdict where R-hat is missing.
      headline: converged.n ? converged : clean.n ? clean : { k: runs.length - warnings - stopped, n: (warnings || stopped) && runs.length },
      divergenceFree: count("divs", (x) => x === 0),
      clean,
      accurate: count("rung", (x) => ["Precision", "Standard"].includes(x)),
      silent: diagnosticHealth(present.filter((m) => !unreported(m))).amongClean,
      divergences: divs.length ? divs.reduce((a, b) => a + b, 0) : null,
      worstRhat: rhats.length ? Math.max(...rhats) : null,
      unreported: present.some(unreported),
    };
  }

  /* The one fraction a small cell shows, as { kind, k, n, word }, for every tab.
   * "clean", "some", "diverged" (none clean, yet all converged) and "none" count clean runs.
   * "unfinished" means that no run finished. */
  function classify({ k, n }, { runs, finished, allConverged, divergences }) {
    if (runs && !finished) return { kind: "unfinished", k: 0, n: runs, word: "finished" };
    if (!n) return null;
    return { kind: k >= n ? "clean" : k ? "some" : allConverged && divergences > 0 ? "diverged" : "none", k, n, word: "clean" };
  }
  /* The verdict on a sampler. "unknown" has no clean rate, because the sampler reports no
   * divergences, so its converged runs are counted under their own word. Null: nothing recorded. */
  function verdict(m) {
    if (!m || outcome(m) === "missing") return null;
    const b = breakdown([m]);
    const known = classify(b.runs ? b.clean : cleanRuns([m]),
      { runs: b.runs, finished: b.completed.k, allConverged: b.state === "near", divergences: b.divergences });
    if (known) return known;
    if (b.converged.n) return { kind: "unknown", ...b.converged, word: "converged" };
    return b.headline.n ? { kind: "unknown", ...b.headline, word: "passed" } : null;
  }
  /* The same verdict on a cell of the Versions tab. It stores counts, and the median R-hat and
   * divergences of its finished runs, so there "converged" means that the median run did. */
  function versionVerdict(cell) {
    const n = finiteNum(cell?.n_seeds), k = finiteNum(cell?.diag_clean), rhat = finiteNum(cell?.max_rhat);
    if (!(n > 0)) return null;
    const statuses = Array.isArray(cell.seed_status) ? cell.seed_status : null;
    const finished = finiteNum(cell.ok_seeds) ?? (statuses?.length ? statuses.filter((x) => x === "ok").length : versionScored(cell) ? n : 0);
    return classify({ k: k ?? 0, n: k == null ? 0 : n },
      { runs: n, finished, allConverged: finished >= n && rhat != null && rhat <= RHAT.clean, divergences: finiteNum(cell.divs) });
  }

  // Only raw speed needs a convergence guard. Accuracy and throughput are measured directly.
  function certified(m) {
    if (outcome(m) !== "ok") return false;
    if (m.sbi || m.pfn) return true;
    if (m.gate === false || diagnosticHealth([m]).warnings || m.bias_ess <= 2 ||
        m.divs > 0 || m.pareto_k > 0.5 || m.max_rhat > 1.05) return false;
    return isGpu(m) ? m.s_exploratory == null || m.s_exploratory > 0 : weakest(m) >= cellSizes(m).Exploratory;
  }

  function candidatesFor(row, key) {
    return Object.entries(row.methods).filter(
      ([id, m]) =>
        id !== "prior_only_control" &&
        !m?.oracle_ref &&
        outcome(m, key) === "ok" &&
        comparable(m, key) &&
        (key !== "wall_s" || (certified(m) && (m.sbi || m.pfn || isGpu(m) || weakest(m) >= cellSizes(m).Intermediate))),
    );
  }
  function winners(row, key) {
    const candidates = candidatesFor(row, key);
    if (!candidates.length) return new Set();
    if (key === "coverage_90") {
      const bestErr = Math.min(...candidates.map(([, m]) => Math.abs(measure(m, key) - 0.9)));
      return new Set(
        candidates.filter(([, m]) => Math.abs(measure(m, key) - 0.9) <= bestErr + 1e-12).map(([id]) => id),
      );
    }
    const optimum = (lower.includes(key) ? Math.min : Math.max)(
      ...candidates.map(([, m]) => measure(m, key)),
    );
    return new Set(candidates.filter(([, m]) => measure(m, key) === optimum).map(([id]) => id));
  }

  // Interpolate on the original scale before plotting. An infinite endpoint
  // with positive weight makes the result infinite, even for an even sample.
  function distribution(cells, key) {
    const runs = cells.filter((m) => (outcome(m) === "ok" || outcome(m, key) === "ok") && !m.unavailable?.includes(key));
    const values = runs.flatMap((m) => {
      // A reported zero-density loss really is infinite.
      if (m.pfn && ["joint_nll", "excess_nll"].includes(key) && m[key + "_infinite"]) return [Infinity];
      const v = measure(m, key);
      return v == null ? [] : [v];
    }).sort((a, b) => a - b);
    function quantile(p) {
      if (!values.length) return null;
      const i = p * (values.length - 1),
        a = values[Math.floor(i)],
        b = values[Math.ceil(i)];
      if (a === b || !Number.isFinite(a)) return a;
      return a + (b - a) * (i % 1);
    }
    return {
      q1: quantile(0.25), median: quantile(0.5), q3: quantile(0.75),
      pass250: runs.filter((m) => weakest(m) >= cellSizes(m).Standard).length,
      measured: values.length,
      health: diagnosticHealth(runs),
    };
  }
  function standing(rows, engines, key) {
    const ranked = engines.map((id) => {
      const cells = rows.map((r) => r.methods[id]);
      return { id, cells, ...distribution(cells.filter((m) => comparable(m, key)), key) };
    });
    const order = (v) => v == null ? Infinity : key === "coverage_90" ? Math.abs(v - 0.9) : lower.includes(key) ? v : -v;
    return ranked.sort((a, b) => order(a.median) - order(b.median));
  }

  /* The statuses of an apin.run.v1 document in seed order, by "case index-method index". A cell_id
   * is b<block>-m<method>, and blocks run over the cases of one seed before the next seed. As in the
   * per_case arrays, seeds that do not apply or were quarantined are left out. */
  function statusesBySeed({ cells, cells_columns: columns, case_ids: cases, methods }) {
    const out = new Map();
    const [id, status, quarantined] = ["cell_id", "status", "quarantined"].map((name) => columns?.indexOf(name) ?? -1);
    if (!Array.isArray(cells) || !cases?.length || !methods?.length || id < 0 || status < 0) return out;
    const seeds = cells.flatMap((cell) => {
      const [, block, method] = /^b(\d+)-m(\d+)$/.exec(cell[id]) ?? [];
      return block === undefined || cell[quarantined] || ["unavailable", "unsupported"].includes(cell[status]) ? []
        : [{ key: `${block % cases.length}-${+method}`, seed: Math.floor(block / cases.length), status: String(cell[status]) }];
    });
    for (const x of seeds.sort((a, b) => a.seed - b.seed)) out.set(x.key, [...(out.get(x.key) ?? []), x.status]);
    return out;
  }
  /* The statuses of one case and method. The counts in per_case have no order, so they serve only
   * where the document has no cells (a large one drops them) or its cells disagree with the counts. */
  function statusList(counts, ordered) {
    if (typeof counts !== "object" || !counts || Array.isArray(counts)) return counts;
    const listed = Object.entries(counts).flatMap(([st, n]) => Array(Math.max(0, Math.floor(n))).fill(st));
    return ordered && [...ordered].sort().join() === [...listed].sort().join() ? ordered : listed;
  }

  // apin.run.v1 reports unrounded case medians. The shorter cells table
  // rounds individual times, so deriving rates from those rows loses precision.
  function adaptBakeoff(doc) {
    if (doc.quarantined_shards?.length) throw new Error("This run contains quarantined shards.");
    const seedStatuses = statusesBySeed(doc);
    const targets = (doc.case_ids ?? Object.keys(doc.per_case)).map((target) => {
      const group = doc.per_case[target];
      const methods = Object.fromEntries(
        (doc.methods ?? Object.keys(group))
          .filter((id) => group[id] && !group[id].status?.unavailable && !group[id].status?.unsupported)
          .map((id) => {
          const a = group[id];
          const bias = a.bias_ess?.bias_ess ?? finiteNum(a.bias_ess);
          const wall = a.median_wall_s,
            evals = posNum(a.median_evals),
            gradEvals = posNum(a.median_grad_evals),
            densityEvals = posNum(a.median_density_evals);
          const maxRhat = finiteNum(a.median_max_rhat) ?? median(a.seed_max_rhat ?? []);
          const divs = finiteNum(a.median_divs) ?? median(a.seed_divs ?? []);
          const docDraws = posNum(doc.n_draws) ?? 1000;
          const contract = contractOf(id, a);
          const apin = {
            ...(contract && { access_contract: contract }),
            ...(docDraws !== 1000 && { n_draws: docDraws }),
            status: statusList(a.status, seedStatuses.get(`${doc.case_ids?.indexOf(target)}-${doc.methods?.indexOf(id)}`)),
            timeout_count: a.timeout_count,
            max_rhat: maxRhat,
            divs,
            gate: a.seed_diag_clean ? diagnosticGate(a.seed_diag_clean, Boolean(a.divs_unreported)) : (a.divs_unreported ? null : convergence(maxRhat, divs)),
            seeds: Object.fromEntries(Object.entries(a).filter(([key]) => key.startsWith("seed_"))
              .map(([key, value]) => [key.slice(5), value])),
            debiased_bias_ess: a.bias_ess?.debiased_bias_ess ?? a.debiased_bias_ess,
            mean_std_risk: a.bias_ess?.mean_std_risk ?? a.mean_std_risk,
            worst_bias_share: a.bias_ess?.worst_bias_share ?? a.worst_bias_share,
            paired_risk: a.paired_risk_vs_numenomics,
            jit_s: a.median_jit_s,
            warmup_s: a.median_warmup_s,
            sampling_s: a.median_sampling_s,
            sample_s: finiteNum(a.median_sample_s ?? a.median_sampling_s),
            total_s: finiteNum(a.median_total_s),
            warmup_evals: a.median_warmup_evals,
            sampling_evals: a.median_sampling_evals,
            min_ess_bulk: finiteNum(a.median_min_ess_bulk),
            min_ess_tail: finiteNum(a.median_min_ess_tail),
            ess_bulk_per_s: finiteNum(a.median_ess_bulk_per_s),
            ess_tail_per_s: finiteNum(a.median_ess_tail_per_s),
            ess_bulk_per_1k_evals: finiteNum(a.median_ess_bulk_per_1k_evals),
            evals_per_draw: finiteNum(a.median_evals_per_draw),
            bias_ess: bias,
            wall_s: wall,
            evals,
            bias_ess_per_s: wall && bias != null ? bias / wall : null,
            bias_ess_per_1k_evals: evals && bias != null ? (bias * 1000) / evals : null,
            rungs: a.rungs,
            median_n_rel: a.median_n_rel,
            worst_group: a.bias_ess?.worst_group,
            reliability: a.reliability,
            compile_s: a.median_compile_s,
            rmst_s: a.rmst_s,
            // A recorded null means that no time exists, so it is kept apart from an absent field.
            ...Object.fromEntries(timesTo400.filter((key) => key in a).map((key) => [key, posNum(a[key])])),
            // Here max_rss_mb is the largest seed. The exporter publishes the median seed, as for every other cost.
            ...(posNum(a.median_max_rss_mb ?? a.max_rss_mb) !== null ? { max_rss_mb: posNum(a.median_max_rss_mb ?? a.max_rss_mb) } : {}),
            ...(a.evals_source ? { evals_source: a.evals_source } : {}),
            ...(a.evals_scope ? { evals_scope: a.evals_scope } : {}),
            ...(a.divs_unreported ? { divs_unreported: true } : {}),
            ...(finiteNum(a.median_max_treedepth_hits) !== null ? { max_treedepth_hits: finiteNum(a.median_max_treedepth_hits) } : {}),
            ...(finiteNum(a.median_max_treedepth_pct) !== null ? { max_treedepth_pct: finiteNum(a.median_max_treedepth_pct) } : {}),
            ...(gradEvals !== null ? { median_grad_evals: gradEvals } : {}),
            ...(densityEvals !== null ? { median_density_evals: densityEvals } : {}),
            routing_kernel: Object.entries(a.routing?.kernel ?? {})
              .map(([k, n]) => k + "×" + n)
              .join("+"),
            predictive: a.predictive_summary,
          };
          return [canonical(id), {
            apin,
            min_ess: bias,
            time_s: wall,
            evals,
            ...(a.divs_unreported ? { divs_unreported: true } : {}),
            ...(finiteNum(a.median_max_treedepth_hits) !== null ? { max_treedepth_hits: finiteNum(a.median_max_treedepth_hits) } : {}),
            ...(finiteNum(a.median_max_treedepth_pct) !== null ? { max_treedepth_pct: finiteNum(a.median_max_treedepth_pct) } : {}),
          }];
        }),
      );
      return { target, suite: doc.hardware_profile + "/" + doc.split, methods };
    });
    if (!targets.some((t) => Object.keys(t.methods).length))
      throw new Error("No scored cases in this run.");
    return {
      schema: 3,
      source_format: "apin_case_summary",
      paper_evals: { targets, n_targets: targets.length },
    };
  }

  function sbiStatus(m, key) {
    if (!m || m.status === "unavailable") return "Unavailable";
    if (m.status !== "ok") return outcomeLabels[outcome(m)];
    if (key && measure(m, key) == null)
      return key === "ref_c2st" && m.unavailable?.includes(key) ? "No ref" : "Unavailable";
    return "Completed";
  }
  function sbiCellFromRaw(raw) {
    const rawStatus = String(raw.status_kind ?? raw.status ?? "ok").toLowerCase();
    const status =
      ["ok", "unavailable", "incomplete"].includes(rawStatus)
        ? rawStatus
        : rawStatus.includes("timeout") || rawStatus.includes("exceeded")
          ? "timeout"
          : rawStatus.includes("skipped") || rawStatus.includes("unsupported token budget")
            ? "skipped"
            : "error";
    return {
      sbi: true,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      energy_score: finiteNum(raw.energy_score ?? raw.mean_energy_score),
      es_skill: finiteNum(raw.es_skill),
      heldout_log_q: finiteNum(raw.heldout_log_q ?? raw.mean_heldout_log_q),
      coverage_90: finiteNum(raw.coverage_90),
      sbc_ks_stat: finiteNum(raw.sbc_ks_stat),
      ref_c2st: finiteNum(raw.ref_c2st ?? raw.ref_c2st_mean),
      ref_sw1: finiteNum(raw.ref_sw1 ?? raw.ref_sw1_mean),
      backend: raw.backend ?? null,
      hardware_used: raw.hardware_used ?? raw.device ?? null,
      train_s: finiteNum(raw.train_s ?? raw.train_wall_s),
      total_wall_k1000_s: finiteNum(raw.total_wall_k1000_s ?? raw.k1000_s),
      infer_ms: finiteNum(raw.infer_ms ?? raw.batch_infer_ms_per_obs ?? raw.infer_wall_ms),
      worst_es: finiteNum(raw.worst_es ?? raw.worst_stratum_es),
    };
  }
  function mergeSbiCells(list) {
    if (list.length === 1) return sbiCellFromRaw(list[0]);
    const cells = list.map(sbiCellFromRaw);
    const statuses = cells.map((c) => c.status);
    const status = statuses.every((s) => s === "ok")
      ? "ok"
      : statuses.every((s) => s === "skipped")
        ? "skipped"
        : statuses.includes("timeout")
          ? "timeout"
          : "incomplete";
    const out = {
      sbi: true,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      n_seeds: cells.length,
      backend: [...new Set(cells.map((c) => c.backend).filter(Boolean))].join(", "),
      hardware_used: [...new Set(cells.map((c) => c.hardware_used).filter(Boolean))].join(", "),
    };
    for (const k of [
      "energy_score",
      "es_skill",
      "heldout_log_q",
      "coverage_90",
      "sbc_ks_stat",
      "ref_c2st",
      "ref_sw1",
      "train_s",
      "total_wall_k1000_s",
      "infer_ms",
      "worst_es",
    ]) {
      out[k] = median(cells.map((c) => c[k]));
    }
    return out;
  }
  function sbiLaneLabel(hw, nSim) {
    const gpuStr = String(hw?.gpu ?? "");
    const match = /RTX \d+\w*|Tesla T4/.exec(gpuStr);
    const dev = match ? match[0] : "GPU/CPU";
    return nSim ? `${dev} · N = ${Number(nSim).toLocaleString("en-US")}` : dev;
  }
  function sbiRowsFromBlock(block) {
    if (!block?.targets?.length) return [];
    const protocol = { ...block.provenance, ...block.protocol };
    return block.targets.map((t) => {
      const nSim = finiteNum(t.n_sim) ?? finiteNum(protocol.n_sim);
      const methods = Object.fromEntries(
        Object.entries(t.methods).map(([id, c]) => [id, Array.isArray(c) ? mergeSbiCells(c) : sbiCellFromRaw(c)]),
      );
      // A column alone cannot distinguish a missing reference from a failed run.
      const cells = Object.values(methods);
      const unavailable = ["ref_c2st", "heldout_log_q", "total_wall_k1000_s", "train_s"]
        .filter((key) => cells.every((m) => measure(m, key) == null));
      for (const cell of cells) cell.unavailable = unavailable;
      for (const id of ["prism", "prism_raw"]) {
        if (methods[id]) methods[id].backend ??= protocol.hardware?.prism_backend;
      }
      return {
        target: t.target,
        lane: sbiLaneLabel(protocol.hardware, nSim),
        protocol: { ...protocol, n_sim: nSim },
        split: t.split === "amortized" ? "dev" : t.split,
        unavailable,
        track: t.track ?? (t.split === "amortized" ? "amortized" : "sbi"),
        suite: 3,
        dim: finiteNum(t.dim),
        obs_dim: finiteNum(t.obs_dim),
        obs_kind: t.obs_kind ?? "dense",
        bounded: Boolean(t.bounded),
        methods,
      };
    });
  }
  function collectUploadedSbiTargets(tracks, fmeta, fallbackNSim) {
    const groups = new Map();
    for (const [track, splitOverride] of tracks) {
      for (const r of track) {
        if (r.scenario && r.scenario !== "in_distribution") continue;
        const fam = r.family_id;
        const meta = fmeta?.[fam] ?? {};
        const tier = meta.split ?? r.split;
        const split = tier === "frontier" ? tier : splitOverride ?? tier ?? "dev";
        const nSim = finiteNum(r.n_sim) ?? finiteNum(meta.n_sim) ?? finiteNum(fallbackNSim);
        const key = `${nSim ?? ""}\0${splitOverride}\0${split}\0${fam}`;
        if (!groups.has(key)) {
          groups.set(key, {
            target: fam,
            track: splitOverride ?? "sbi",
            split,
            n_sim: nSim,
            dim: meta.theta_dim ?? (Number(/_(\d+)d$/.exec(fam)?.[1]) || null),
            obs_dim: meta.obs_dim ?? null,
            obs_kind: meta.obs_kind ?? "dense",
            bounded: Boolean(meta.has_bounded_support),
            methods: Object.create(null),
          });
        }
        const bucket = groups.get(key).methods;
        if (!bucket[r.method_id]) bucket[r.method_id] = [];
        bucket[r.method_id].push(r);
      }
    }
    return [...groups.values()].sort((a, b) => (a.n_sim ?? 0) - (b.n_sim ?? 0));
  }
  function sbiRowsFromBenchUpload(data) {
    if (data?.provenance?.schema_version === "prism.lighthouse.v1" && data.targets) return sbiRowsFromBlock(data);
    const source =
      data?.schema_version === "prism.lighthouse.v1" ? data.lighthouse
        : data?.schema_version === "prism.sbi_bench.v2" ? data : null;
    if (!source) return null;
    const protocol = { ...source.protocol, ...data.protocol };
    for (const key of ["hardware", "n_sim", "n_eval", "n_draws", "n_ref_cases", "timeout_policy", "oracle_polisher", "tiers"])
      protocol[key] = data[key] ?? source[key] ?? protocol[key];
    return sbiRowsFromBlock({
      protocol,
      targets: collectUploadedSbiTargets(
        [
          [source.track_a_sbi ?? [], null],
          [source.track_c_amortized ?? [], "amortized"],
        ],
        source.family_meta,
        protocol.n_sim,
      ),
    });
  }
  function pfnCellFromRaw(raw, methodId, targetMeta) {
    const rawStatus = String(raw?.status ?? (Number(raw?.failures ?? 0) === 0 ? "ok" : "error"));
    const status =
      rawStatus === "ok"
        ? "ok"
        : rawStatus === "skipped" || rawStatus === "unavailable"
          ? "skipped"
          : rawStatus === "timeout"
            ? "timeout"
            : "error";
    const infFields = raw?.infinite_fields ?? {};
    const rawJnll = raw?.joint_nll ?? raw?.joint_nll_per_response;
    const rawExcess = raw?.excess_nll;
    const jnllInf = Boolean(raw?.joint_nll_infinite || infFields.joint_nll || rawJnll === Infinity);
    const excessInf = Boolean(
      raw?.excess_nll_infinite || infFields.excess_nll || rawExcess === Infinity || (jnllInf && targetMeta?.grade === "A"),
    );
    return {
      pfn: true,
      oracle_ref: methodId === "ExactBayesOracle",
      no_ambient_density: Boolean(targetMeta?.latent),
      no_oracle: Boolean(targetMeta?.grade && targetMeta.grade !== "A"),
      no_decision: !targetMeta?.has_decision,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      skip_reason: raw?.skip_reason ?? null,
      provenance: raw?.provenance ?? null,
      contrast_mode: raw?.contrast_mode ?? null,
      k: finiteNum(raw?.k ?? targetMeta?.k),
      energy_score: finiteNum(raw?.energy_score ?? raw?.energy),
      joint_nll: jnllInf ? null : finiteNum(rawJnll),
      joint_nll_infinite: jnllInf,
      marginal_crps: finiteNum(raw?.marginal_crps),
      marginal_nll: finiteNum(raw?.marginal_nll),
      decision_crps: finiteNum(raw?.decision_crps),
      excess_nll: excessInf ? null : finiteNum(rawExcess),
      excess_nll_infinite: excessInf,
      coverage_90: finiteNum(raw?.coverage_90 ?? raw?.cov90 ?? raw?.coverage?.["0.9"] ?? raw?.coverage?.[0.9]),
      infer_ms: finiteNum(
        raw?.infer_ms ?? raw?.warm_ms ?? (Number.isFinite(raw?.warm_seconds) ? 1000 * raw.warm_seconds : null),
      ),
      train_s: finiteNum(raw?.train_s ?? raw?.train_seconds),
    };
  }
  // The paired estimate uses unrounded task scores. Never infer its interval
  // from the two aggregate scores, or substitute the balanced TabPFN variant.
  function pairedEnergy(target, intervals) {
    const hero = target.track === "blind" || target.split === "blind" ? "NumenomicsPFNAuto" : "NumenomicsPFN";
    const comparator = "PriorLabsTabPFNV2";
    const a = target.methods[hero], b = target.methods[comparator];
    if (a?.status !== "ok" || b?.status !== "ok") return null;
    const pair = intervals.find((entry) =>
      entry.family === target.target && entry.hero === hero && entry.comparator === comparator &&
      (entry.k == null || target.k == null || entry.k === target.k));
    const energy = pair?.energy;
    const mean = finiteNum(energy?.mean_diff);
    const low = finiteNum(energy?.ci95_low);
    const high = finiteNum(energy?.ci95_high);
    if (mean != null && low != null && high != null && low <= high) {
      return { mean, low, high, outcome: high < 0 ? "win" : low > 0 ? "loss" : "overlap" };
    }
    const estimate = mean ?? (a.energy_score != null && b.energy_score != null ? a.energy_score - b.energy_score : null);
    return estimate == null ? null : { mean: estimate, low: null, high: null, outcome: "estimate" };
  }

  function pfnRowsFromBlock(block) {
    if (!block?.targets?.length) return [];
    const intervals = Object.values(block.paired_intervals ?? {}).flat();
    const device = block.provenance?.torch_device;
    const hardware = device?.startsWith("cuda") ? block.provenance.cuda_device || "CUDA" : device?.toUpperCase() || "CPU";
    return block.targets.map((t) => {
      const rawMethods = t.methods ?? {};
      const hasDecision =
        Boolean(t.has_decision) ||
        Object.values(rawMethods).some((c) => finiteNum(c?.decision_crps) !== null);
      const targetMeta = { ...t, has_decision: hasDecision };
      const row = {
        target: t.target,
        track: t.track ?? (t.split === "blind" ? "blind" : "declared"),
        lane: hardware + " · paired",
        split: t.split,
        grade: t.grade ?? null,
        suite: 4,
        dim: finiteNum(t.dim ?? t.n_queries),
        n_context: finiteNum(t.n_context),
        feature_dim: finiteNum(t.feature_dim),
        binary: Boolean(t.binary),
        latent: Boolean(t.latent),
        has_decision: hasDecision,
        k: finiteNum(t.k),
        methods: Object.fromEntries(
          Object.entries(rawMethods).map(([id, c]) => [id, pfnCellFromRaw(c, id, targetMeta)]),
        ),
      };
      row.paired = pairedEnergy(row, intervals);
      return row;
    });
  }
  function pfnRowsFromUpload(data) {
    if (Array.isArray(data?.targets) && (Array.isArray(data.declared_methods) || Array.isArray(data.blind_methods))) {
      return pfnRowsFromBlock(data);
    }
    const isSotaSchema = data?.schema_version === "pfn_ppd.sota.v1";
    const isApinPfnSchema =
      data?.schema_version === "apin.pfn_ppd.v1" ||
      (!data?.schema_version &&
        data?.suite_id === "apin.pfn_ppd.v1" &&
        (Array.isArray(data?.rows) ||
          Array.isArray(data?.sota_k10_rows) ||
          Array.isArray(data?.blind_rows) ||
          Array.isArray(data?.reports) ||
          Array.isArray(data?.summaries)));
    if (!isSotaSchema && !isApinPfnSchema) return null;
    const fmeta = data.family_meta ?? {};
    const normalizeRecord = (r) => {
      const family =
        r?.family ??
        (Array.isArray(r?.suite) && r.suite.length === 1
          ? r.suite[0]
          : typeof r?.suite === "string"
            ? r.suite
            : Array.isArray(r?.suite) && r.suite.length > 1
              ? r.suite.join("+")
              : "pfn_suite");
      return { ...r, family, method: r?.method ?? r?.method_id };
    };
    const fallbackList = (data.rows ?? data.reports ?? data.summaries ?? []).map(normalizeRecord);
    const hasExplicitSplit = Boolean(data.sota_k10_rows?.length || data.blind_rows?.length);
    const isBlindRecord = (r) =>
      r.track === "blind" ||
      r.split === "blind" ||
      fmeta[r.family]?.track === "blind" ||
      String(r.family).startsWith("blind_");
    const declaredRows = hasExplicitSplit
      ? (data.sota_k10_rows?.length ? data.sota_k10_rows : fallbackList.filter((r) => !isBlindRecord(r))).map(
          normalizeRecord,
        )
      : fallbackList.filter((r) => !isBlindRecord(r));
    const blindRows = hasExplicitSplit
      ? (data.blind_rows ?? []).map(normalizeRecord)
      : fallbackList.filter(isBlindRecord);
    const declaredOrder = [
      "NumenomicsPFN",
      "NumenomicsPFNDyadic",
      "PriorLabsTabPFNV2",
      "PriorLabsTabPFNBalanced",
      "EpICL",
      "NGBoost",
      "NumPyHMC",
      "ConjugateRidge",
      "ExactBayesOracle",
    ];
    const blindOrder = [
      "NumenomicsPFNAuto",
      "EpICL",
      "EpiCopula",
      "PriorLabsTabPFNV2",
      "PriorLabsTabPFNBalanced",
      "NGBoost",
      "ConjugateRidge",
    ];
    const targets = [];
    const byDeclared = new Map();
    for (const r of declaredRows) {
      if (!byDeclared.has(r.family)) byDeclared.set(r.family, Object.create(null));
      byDeclared.get(r.family)[r.method] = r;
    }
    for (const [fam, group] of byDeclared) {
      const meta = fmeta[fam] ?? {};
      const extraIds = Object.keys(group).filter((id) => !declaredOrder.includes(id));
      const orderedIds = [
        ...declaredOrder.filter(
          (id) =>
            group[id] ||
            (isSotaSchema && ((id === "ExactBayesOracle" && meta.grade !== "A") || (id === "EpICL" && meta.binary))),
        ),
        ...extraIds,
      ];
      const methods = Object.create(null);
      for (const id of orderedIds) {
        methods[id] =
          group[id] ??
          (id === "ExactBayesOracle"
            ? { status: "skipped", skip_reason: "grade_a_only" }
            : { status: "skipped", skip_reason: "continuous_only" });
      }
      const firstRow = Object.values(group)[0];
      targets.push({
        target: fam,
        track: "declared",
        split: meta.split ?? firstRow?.split ?? "dev",
        grade: meta.grade ?? firstRow?.grade ?? null,
        dim: meta.n_queries ?? null,
        n_context: meta.n_context ?? null,
        feature_dim: meta.feature_dim ?? null,
        binary: Boolean(meta.binary),
        latent: Boolean(meta.latent),
        has_decision:
          Boolean(meta.has_decision) || Object.values(group).some((r) => finiteNum(r?.decision_crps) !== null),
        k: firstRow?.k ?? null,
        methods,
      });
    }
    const byBlind = new Map();
    for (const r of blindRows) {
      if (!byBlind.has(r.family)) byBlind.set(r.family, Object.create(null));
      byBlind.get(r.family)[r.method] = r;
    }
    for (const [fam, group] of byBlind) {
      const meta = fmeta[fam] ?? {};
      const extraIds = Object.keys(group).filter((id) => !blindOrder.includes(id));
      const ids = [...blindOrder.filter((id) => group[id]), ...extraIds];
      const methods = Object.fromEntries(ids.map((id) => [id, group[id]]));
      const firstRow = Object.values(group)[0];
      targets.push({
        target: fam,
        track: "blind",
        split: "blind",
        grade: "blind",
        dim: meta.n_queries ?? null,
        n_context: meta.n_context ?? null,
        feature_dim: meta.feature_dim ?? null,
        binary: Boolean(meta.binary),
        latent: Boolean(meta.latent),
        has_decision:
          Boolean(meta.has_decision) || Object.values(group).some((r) => finiteNum(r?.decision_crps) !== null),
        k: firstRow?.k ?? null,
        methods,
      });
    }
    return pfnRowsFromBlock({ targets, paired_intervals: data.paired_intervals, provenance: data.environment });
  }
  // Dimensions without a suffix come from harness.models and apin_eval/{friends,gpu}_targets.py.
  const dimensions = new Map(
    Object.entries({
      pdb_eight_schools_centered: 10,
      pdb_eight_schools_noncentered: 10,
      pdb_gp_regr: 3,
      pdb_garch11: 4,
      pdb_low_dim_gauss_mix: 5,
      pdb_blr: 6,
      pdb_lotka_volterra: 8,
      pdb_arma11: 4,
      pdb_diamonds: 26,
      pdb_radon_variable_intercept_slope_noncentered: 175,
      pdb_bym2_offset_only: 3845,
      pdb_varying_intercepts: 57,
      pdb_stochastic_volatility: 203,
      pdb_roaches_zinb: 28,
      pdb_r2d2m2_multilevel: 51,
      pdb_gdsem_heteroscedastic: 220,
      pdb_mv_regression_lkj: 99,
      pdb_multinomial_hier: 75,
      friends_few_group_j4: 6,
      friends_ordinal_j5_k4: 17,
      friends_hmetad_sdt: 22,
      friends_gp_lengthscale_funnel: 27,
      friends_bnn_xor_moons: 28,
      friends_breast_cancer_bnn: 259,
      friends_digits_bnn: 612,
      bnn_sinusoidal_tanh3: 11,
      bnn_forest_fire_tanh3: 44,
      bnn_diabetes_tanh3: 38,
      friends_horseshoe_sparse: 244,
      friends_pk_ode_hier: 49,
      friends_meas_error_missing: 199,
      friends_dyadic_network: 188,
      friends_weibull_survival: 57,
      friends_mrp_crossed_logistic: 95,
      friends_hmm_regime: 42,
      gpu_hier_500g_20k: 507,
    }),
  );
  // The same models written directly in `.num`, one Cascade run each, in the shape of the other cells.
  // Their wall time already includes compiling.
  const nativeCells = (block) => new Map((block?.cases ?? []).map((c) => [c.target, {
    ...c, access_contract: "native", bias_ess_per_1k_evals: c.evals > 0 ? (c.bias_ess * 1000) / c.evals : null, n_draws: block.n_draws,
    ess_bulk_per_s: c.min_ess_bulk_per_s, ess_tail_per_s: c.min_ess_tail_per_s, sample_s: c.sampling_s,
    status: c.seeds?.status ?? "ok", wall_includes_compile: Boolean(block.wall_s_includes_compile),
  }]));
  function benchmarkRows(data) {
    const uploadedSbi = sbiRowsFromBenchUpload(data);
    if (uploadedSbi) return uploadedSbi;
    const uploadedPfn = pfnRowsFromUpload(data);
    if (uploadedPfn) return uploadedPfn;
    const rows = [];
    function add(target, suite, methods, dim, extra) {
      const [lane, split] = suite.split("/");
      const applied = /^(applied|textbook)/.test(split);
      const bnn = applied && (target.includes("bnn") || Object.values(methods).some((m) => m.predictive));
      if (lane.startsWith("gpu-")) {
        methods = Object.fromEntries(Object.entries(methods).map(([id, m]) => [id, { ...m, gpu: true }]));
      }
      // walnutpie never emits divergence flags. Older releases stored that silence as zeros, which
      // would credit it with divergence-free runs.
      const walnut = methods.walnutpie;
      if (walnut && !walnut.divs_unreported && [walnut.seeds?.divs ?? walnut.divs].flat().every((x) => !x))
        methods = { ...methods, walnutpie: { ...walnut, divs: null, divs_unreported: true,
          ...(walnut.seeds?.divs && { seeds: { ...walnut.seeds, divs: walnut.seeds.divs.map(() => null) } }) } };
      rows.push({
        target,
        lane,
        split: applied ? (bnn ? "bnn" : "classical") : split,
        suite: lane.startsWith("gpu-") ? 2 : applied ? 1 : 0,
        methods,
        dim: dim ?? dimensions.get(target) ?? (Number(/_(\d+)d$/.exec(target)?.[1]) || null),
        ...extra,
      });
    }
    if (data.schema_version === "v3.2-colab-gpu-t4") {
      const cases = new Map();
      for (const run of data.runs)
        for (const c of run.metrics.cases) {
          if (!cases.has(c.case)) cases.set(c.case, Object.create(null));
          cases.get(c.case)[run.method] = {
            ...c,
            ...(finiteNum(c.sample_s ?? c.sampling_s) !== null && { sample_s: finiteNum(c.sample_s ?? c.sampling_s) }),
            precision: run.precision,
            s_exploratory: run.s_exploratory,
            s_standard: run.s_standard,
            bias_ess_per_s: c.wall_s && c.bias_ess != null ? c.bias_ess / c.wall_s : null,
          };
        }
      for (const [name, methods] of cases) add(name, "gpu-T4/" + (data.split ?? "gpu"), methods);
      return rows;
    }
    const release = normalizeRelease(data);
    if (!["apin_case_summary", BAKEOFF_FORMAT].includes(release.source_format)) return [];
    const native = nativeCells(release.full_native);
    const retryByTarget = new Map(
      (release.reactive_retry?.targets ?? []).map((t) => [
        `${t.suite}\0${t.target}`,
        {
          methods: Object.fromEntries(Object.entries(t.methods ?? {}).map(([id, cell]) => [id, cell.apin ?? cell])),
          ...(t.thermal_audit && { thermal_audit: t.thermal_audit }),
        },
      ]),
    );
    for (const t of release.paper_evals?.targets ?? []) {
      add(
        t.target,
        t.suite,
        Object.fromEntries(Object.entries(t.methods).map(([id, cell]) => [id, cell.apin])),
        t.dim,
        {
          source: t.suite,
          ...(t.parity_receipt && { parity_receipt: t.parity_receipt }),
          ...(t.thermal_audit && { thermal_audit: t.thermal_audit }),
          ...(t.sealed_holdout != null && { sealed_holdout: t.sealed_holdout }),
          ...(native.has(t.target) && t.suite.startsWith("cpu-") && { native: native.get(t.target) }),
          ...(retryByTarget.has(`${t.suite}\0${t.target}`) && { retry: retryByTarget.get(`${t.suite}\0${t.target}`) }),
        },
      );
    }
    const friends = release.friends;
    if (friends) {
      const suite = release.provenance?.sources?.find((x) => x.suite?.endsWith("/applied"))?.suite;
      const cpuLanes = lanesFor(rows, 0);
      const defaultLane = friends.hardware_profile ?? suite?.split("/")[0] ?? (cpuLanes.length === 1 ? cpuLanes[0] : "CPU");
      const laneOf = (c) => c.hardware_profile ?? c.suite?.split("/")[0] ?? defaultLane;
      const groups = new Map();
      for (const cell of [...friends.classical, ...friends.bnn_posterior]) {
        const lane = laneOf(cell);
        const key = lane + "/" + cell.model;
        if (!groups.has(key)) groups.set(key, { lane, model: cell.model, methods: Object.create(null) });
        const predictive = friends.nn_bnn?.find((p) =>
          p.model === cell.model && p.method === cell.method && laneOf(p) === lane);
        groups.get(key).methods[cell.method] = { ...cell.apin, predictive };
      }
      for (const { lane, model, methods } of groups.values()) add(model, lane + "/applied", methods);
    }
    if (release.prism_sbi?.targets) {
      rows.push(...sbiRowsFromBlock(release.prism_sbi));
    }
    if (release.pfn_ppd?.targets) {
      rows.push(...pfnRowsFromBlock(release.pfn_ppd));
    }
    return rows;
  }

  // The report groups models by subject. Development splits stay in the data.
  const sections = ["synthetic", "posteriordb", "applied", "bnn", "gpu", "simulation"];
  const isPosteriordbSplit = (split) =>
    Boolean(
      split &&
        (split.startsWith("posteriordb") ||
          split.startsWith("v08_posteriordb") ||
          split === "v08_orthogonal"),
    );
  const isBnnSplit = (split) => split === "bnn" || split === "v08_bnn";
  const isMixedV08Split = (split) => split === "v08_frontier" || split === "v08_frontier_dev";
  function sectionOf({ suite, split, target }) {
    if (suite >= 3) return "simulation";
    if (suite === 2) return "gpu";
    if (isMixedV08Split(split)) {
      if (target.startsWith("pdb_")) return "posteriordb";
      if (target.startsWith("bnn_") || (target.startsWith("friends_") && target.includes("bnn"))) return "bnn";
      if (target.startsWith("friends_")) return "applied";
      return "synthetic";
    }
    if (isBnnSplit(split)) return "bnn";
    if (suite === 1 || target.startsWith("friends_")) return "applied";
    return isPosteriordbSplit(split) ? "posteriordb" : "synthetic";
  }

  // The methods this project develops, in display order. A release that never
  // recorded its access contract is not labelled white-box or black-box.
  function ownMethods(rows) {
    const contracts = new Map();
    for (const r of rows)
      for (const [id, m] of Object.entries(r.methods)) contracts.set(id, contracts.get(id) ?? m.access_contract ?? null);
    const kind = (id) => id.startsWith("cascade_v06_") ? id.slice(12) : contracts.get(id);
    const cascade = ["numenomics", "cascade_v06_whitebox", "cascade_v06_blackbox"].map((id) =>
      ({ whitebox: { id, name: "White-box", mark: "white" }, blackbox: { id, name: "Black-box", mark: "black" } })[kind(id)] ??
      { id, name: "Cascade", mark: "own" }).sort((a, b) => (a.mark === "black") - (b.mark === "black"));
    return [
      ...cascade,
      { id: "numenomics_gpu_t4", name: "Cascade", mark: "own" },
      { id: "prism", name: "Prism", mark: "own" },
      { id: "prism_raw", name: "Prism raw", mark: "own2" },
      { id: "NumenomicsPFN", name: "PFN v2", mark: "own" },
      { id: "NumenomicsPFNDyadic", name: "PFN Dyadic", mark: "own2" },
      { id: "NumenomicsPFNAuto", name: "PFN Auto", mark: "own" },
    ].filter(({ id }) => contracts.has(id));
  }

  // Peers can be carried over from an earlier release together with contrasts
  // against that release's Cascade. Keep only contrasts this row can reproduce.
  function pairedRisk(row, id) {
    const pair = row.methods[id]?.paired_risk;
    if (id === "numenomics" || finiteNum(pair?.mean_diff) == null) return null;
    const own = finiteNum(row.methods.numenomics?.mean_std_risk), peer = finiteNum(row.methods[id].mean_std_risk);
    if (own == null || peer == null) return pair;
    return Math.abs(own - peer - pair.mean_diff) <= 1e-6 * Math.max(1, Math.abs(own - peer)) ? pair : null;
  }

  // Runs with a recorded full cleanliness verdict. Samplers without divergence reporting
  // (`divs_unreported`) are unknown / n/a (`n = 0`) rather than falsely credited as clean.
  function cleanRuns(cells) {
    const measurable = cells.filter((m) => !(m?.divs_unreported || m?.apin?.divs_unreported));
    const { clean, warnings } = diagnosticHealth(measurable);
    return { k: clean, n: clean + warnings };
  }

  // A run can finish and still fail the referee. Keep execution counts,
  // target-level eligibility and convergence separate throughout the report.
  function reportGroups(rows) {
    const groups = new Map();
    for (const row of rows) {
      const { suite, lane, split, track } = row;
      const mixed = isMixedV08Split(split);
      const groupSplit = mixed ? `${split}/${sectionOf(row)}` : split;
      const keepSplit = suite === 1 || isPosteriordbSplit(split) || isBnnSplit(split) || mixed;
      const key = [suite, lane, keepSplit ? groupSplit : track].join("/");
      if (!groups.has(key)) groups.set(key, { suite, lane, split: groupSplit, track, targets: [] });
      groups.get(key).targets.push(row);
    }
    return [...groups.values()].sort((a, b) =>
      a.suite - b.suite || a.lane.localeCompare(b.lane, "en", { numeric: true }));
  }

  function reportStats({ suite, targets, track }) {
    const gpu = suite === 2;
    const cpu = suite < 2;
    const id = cpu ? "numenomics" : gpu ? "numenomics_gpu_t4" : suite === 3 ? "prism"
      : track === "blind" ? "NumenomicsPFNAuto" : "NumenomicsPFN";
    const cells = targets.map((r) => r.methods[id] ?? (gpu ? r.methods.numenomics : undefined));
    const statuses = cells.flatMap((m) => m?.seeds?.status ?? (m?.status ? m.status : []))
      .filter((status) => status !== "unavailable" && status !== "unsupported" && status !== "skipped");
    const ok = statuses.filter((x) => x === "ok").length;
    const measured = cells.filter((m) => m?.gate != null);
    const outcomes = cells.map((m) => outcome(m));
    const marks = targets.map((r, i) => {
      const m = cells[i];
      if (outcomes[i] !== "ok") return "missing";
      if (gpu) {
        const peer = r.methods.blackjax_nuts_t4?.bias_ess;
        if (m.bias_ess == null || peer == null) return "missing";
        return m.bias_ess >= peer ? "met" : "other";
      }
      if (cpu) return weakest(m) >= cellSizes(m).Standard ? "met" : "other";
      if (suite === 3) return winners(r, "energy_score").has(id) ? "met" : "other";
      return !r.paired ? "missing" : r.paired.mean < 0 ? "met" : "other";
    });
    const metric = suite < 3 ? "bias_ess" : suite === 3 ? "es_skill" : "energy_score";
    const score = cells.some(Boolean) ? distribution(cells, metric).median : null;
    return {
      metric, score, marks, ok, total: statuses.length,
      health: diagnosticHealth(cells),
      flagged: cells.map((m) => diagnosticHealth([m])).filter((h) => h.warnings || h.unwarned).length,
      met: marks.filter((v) => v === "met").length,
      measured: measured.length,
      converged: measured.filter((m) => m.gate).length,
    };
  }

  // Keep the original decimal spellings and key order for archive downloads.
  function restoreArchive(text, parts) {
    const files = JSON.parse(text).atlas.cell_files;
    if (parts.length !== files.length) throw new Error("Missing archive records.");
    const cells = parts.map((part) => part.trim().slice(1, -1)).join(",");
    return text.replace('"cell_files":' + JSON.stringify(files), () => '"cells":{' + cells + "}");
  }

  const versionScored = (cell) => ["ok", "flagged", "silent_fail"].includes(cell.status);

  function versionMeasure(cell, key) {
    if (!cell || typeof cell !== "object") return null;
    if (key === "wall_s" || key === "evals") {
      return posNum(cell[key]);
    }
    return versionScored(cell) ? finiteNum(cell[key]) : null;
  }

  function versionStanding(rows, versionIds, key) {
    const quantile = (sorted, p) => {
      if (!sorted.length) return null;
      const idx = (sorted.length - 1) * p;
      const lo = Math.floor(idx), hi = Math.ceil(idx);
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
    };
    return versionIds.map((id) => {
      const cells = rows.map((r) => r.versions?.[id] ?? null);
      const vals = cells
        .map((c) => versionMeasure(c, key))
        .filter((v) => v !== null)
        .sort((a, b) => a - b);
      const okCount = cells.filter((c) => c?.status === "ok").length;
      return {
        id,
        cells,
        measured: vals.length,
        ok: okCount,
        median: quantile(vals, 0.5),
        q1: quantile(vals, 0.25),
        q3: quantile(vals, 0.75),
      };
    });
  }

  // Heat strength, 0 to 1, for a set of values that spans orders of magnitude. The best is
  // the largest value, or the smallest where lower is better. Each step is a ratio to the best value in the set, so 10× behind
  // looks the same in every row, and near ties stay near in colour. The window is
  // fixed: HEAT_DECADES or more behind the best is 0, as is a value without a logarithm.
  // Bounded measures, such as shares and coverage, stay linear and do not belong here.
  const HEAT_DECADES = 4;
  function heat(values, lowerIsBetter = false) {
    const logs = values.map((v) => (posNum(v) === null ? -Infinity : (lowerIsBetter ? -1 : 1) * Math.log10(v)));
    const best = Math.max(...logs);
    return logs.map((x) => (x === -Infinity ? 0 : Math.max(0, 1 - (best - x) / HEAT_DECADES)));
  }

  // One version against nutpie on one suite and lane. A failed run scores zero,
  // so an early version cannot improve its median by failing on hard models.
  // Skip finished runs that did not record this measure.
  function versionProgress(rows, id, key) {
    const ratios = rows.flatMap((r) => {
      const cell = r.versions?.[id], peer = versionMeasure(r.nutpie, key);
      if (!cell || !(peer > 0)) return [];
      const value = versionMeasure(cell, key);
      return value == null && versionScored(cell) ? [] : [(value ?? 0) / peer];
    });
    const cells = rows.map((r) => r.versions?.[id]).filter(Boolean);
    const sum = (field) => cells.reduce((total, c) => total + (finiteNum(c[field]) ?? 0), 0);
    return {
      n: ratios.length,
      ahead: ratios.filter((v) => v > 1).length,
      median: median(ratios),
      clean: { k: sum("diag_clean"), n: sum("n_seeds") },
    };
  }

  return {
    completion(targets, method) {
      const totals = [0, 0, 0, 0];
      for (const target of targets) {
        for (const status of target.methods[method]?.seeds.status ?? []) {
          const i = ["ok", "incomplete", "timeout"].indexOf(status);
          totals[i < 0 ? 3 : i]++;
        }
      }
      return { totals, n: totals.reduce((a, b) => a + b, 0) };
    },

    // R-hat or divergences that were never recorded (null per seed) cannot pass.
    allPass({ seeds }, expected) {
      return (
        expected > 0 &&
        seeds.status.length === expected &&
        new Set(seeds.seed).size === expected &&
        seeds.status.every(
          (status, i) =>
            status === "ok" &&
            Number.isFinite(seeds.max_rhat?.[i]) &&
            seeds.max_rhat[i] <= 1.01 &&
            seeds.divs?.[i] === 0,
        )
      );
    },

    atlasCompletion(atlas, method) {
      const cells = atlas.targets.map((t) => atlas.cells[t][method]).filter(Boolean);
      return ["ok_count", "n"].map((k) => cells.reduce((sum, c) => sum + c[k], 0));
    },

    readRelease,
    serializeBundle,
    laneName,
    lanesFor,
    peerRule,
    reportGroups,
    reportStats,
    engineName,
    iidSizesFor,
    iidSize,
    iidLabel,
    certified,
    outcome,
    outcomeLabels,
    diagnosticHealth,
    RHAT,
    tierOf,
    runsOf,
    breakdown,
    verdict,
    versionVerdict,
    wilson,
    candidatesFor,
    winners,
    sbiStatus,
    distribution,
    standing,
    lower,
    costs,
    comparable,
    costGap,
    runCostGap,
    measure,
    benchmarkRows,
    restoreArchive,
    isApinRunPayload,
    adaptApinRunRecords,
    normalizeRelease,
    versionMeasure,
    versionStanding,
    versionProgress,
    HEAT_DECADES,
    heat,
    sections,
    sectionOf,
    ownMethods,
    pairedRisk,
    cleanRuns,
  };
})();
if (typeof module !== "undefined") module.exports = EvalResults;
