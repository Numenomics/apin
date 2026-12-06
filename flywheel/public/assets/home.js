/* Overview page: live Flywheel stats, 6 arena cards, join prompt, and two-mode interactive
   browser demo contrasting the mode-hopping trap (pooled vs per-run S(b, r)) with a curved banana. */
(function () {
  "use strict";
  const { $, esc, fmt, status, cmd, ARENAS } = apin;

  apin.mount("home");

  $("#join-prompt").innerHTML = cmd(apin.JOIN_PROMPT, { prose: true });
  $("#way-bench").innerHTML = cmd("uv run apin slice0 --no-stan\nuv run apin arenas --arena all");

  $("#arena-cards").innerHTML = ARENAS.map(
    (a) =>
      `<a class="arena-card" href="/benchmarks/#arena=${encodeURIComponent(a.id)}">` +
      `<h3><i class="swatch" style="background:${a.color}"></i>${esc(a.label)}</h3>` +
      `<p>${esc(a.desc)}</p>` +
      `<span class="mono">Primary: ${esc(a.metric)}</span></a>`
  ).join("");

  /* Live Flywheel totals (gracefully falls back to static snapshot if previewed without Worker) */
  (async function loadStats() {
    try {
      const ov = await apin.api.overview();
      const t = ov.totals || {};
      $("#live-stats").innerHTML =
        `<span><b>${fmt.int(t.verified)}</b> verified runs</span>` +
        `<span><b>${fmt.int((ov.views || []).length)}</b> active views</span>` +
        `<span><b>${fmt.int(t.frontier_steps)}</b> frontier steps</span>` +
        (Number(t.contributors) > 0
          ? `<span><b>${fmt.int(t.contributors)}</b> contributors</span>`
          : `<span><b>open</b> for community submissions</span>`);
    } catch {
      try {
        const snap = await apin.getJSON("/data/v3_baseline.json");
        const runs = snap.runs || [];
        const views = new Set(runs.map((r) => `${r.arena}::${r.hardware_profile}::${r.suite}`));
        $("#live-stats").innerHTML =
          `<span><b>${fmt.int(runs.length)}</b> verified baseline runs</span>` +
          `<span><b>${fmt.int(views.size)}</b> active (arena, profile, suite) views</span>` +
          `<span><b>6</b> arenas · <b>3</b> hardware profiles</span>`;
      } catch {
        $("#live-stats").textContent = "6 arenas · 3 unpooled hardware profiles · verifier-owned scoring";
      }
    }
  })();

  /* ---------- interactive hero demo ---------- */
  const field = $("#plot-field");
  const draws = $("#plot-draws");
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let mode = "bimodal";
  let run = null;
  let frame = 0;
  let visible = false;
  let lastTime = 0;

  function gauss() {
    let u = 0;
    while (u === 0) u = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
  }

  function sizeCanvas(canvas) {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(box.width * dpr));
    canvas.height = Math.max(1, Math.round(box.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: box.width, h: box.height };
  }

  /* ---- Mode 1: Separated bimodal 2D target (4 independent local chains trapped in 1 mode each) ---- */
  const BI = {
    MU: 3.0,
    SIG: 0.72,
    VIEW: { x0: -6.2, x1: 6.2, y0: -3.8, y1: 3.8 },
    TRUE_SD_X: Math.sqrt(3.0 * 3.0 + 0.72 * 0.72),
    MAX_STEPS: 1400,
    COLORS: ["#2a78d6", "#1baf7a", "#eb6834", "#6250d6"],
  };

  /* ---- Mode 2: Curved banana target (classic single-chain RWM) ---- */
  const BAN = {
    S: 1.5,
    B: 0.4,
    VIEW: { x0: -5.4, x1: 5.4, y0: -4.2, y1: 9.6 },
    STEP: 1.1,
    BATCH: 500,
    Z: 2.576,
    GATE: 0.1,
    BUDGET: 300000,
  };
  BAN.SD = [BAN.S, Math.sqrt(1 + 2 * BAN.B * BAN.B * BAN.S ** 4)];
  const banLogp = (x, y) => -(x * x) / (2 * BAN.S * BAN.S) - (y - BAN.B * (x * x - BAN.S * BAN.S)) ** 2 / 2;

  function drawField() {
    const { ctx, w, h } = sizeCanvas(field);
    const css = getComputedStyle(document.documentElement);
    const view = mode === "bimodal" ? BI.VIEW : BAN.VIEW;
    const px = (x) => ((x - view.x0) / (view.x1 - view.x0)) * w;
    const py = (y) => h - ((y - view.y0) / (view.y1 - view.y0)) * h;
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = css.getPropertyValue("--rule-2").trim();

    if (mode === "bimodal") {
      for (const cx of [-BI.MU, BI.MU]) {
        for (const r of [1, 2, 3]) {
          ctx.beginPath();
          for (let i = 0; i <= 64; i += 1) {
            const a = (i / 64) * Math.PI * 2;
            const x = px(cx + r * BI.SIG * Math.cos(a));
            const y = py(r * BI.SIG * Math.sin(a));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.closePath();
          ctx.stroke();
        }
      }
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px(0), 0);
      ctx.lineTo(px(0), h);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      for (const r of [1, 2, 3]) {
        const c = (r * r) / 2;
        const xm = BAN.S * Math.sqrt(2 * c);
        const upper = [];
        const lower = [];
        for (let i = 0; i <= 120; i += 1) {
          const x = -xm + (2 * xm * i) / 120;
          const rest = Math.sqrt(Math.max(0, 2 * c - (x * x) / (BAN.S * BAN.S)));
          const mid = BAN.B * (x * x - BAN.S * BAN.S);
          upper.push([px(x), py(mid + rest)]);
          lower.push([px(x), py(mid - rest)]);
        }
        ctx.beginPath();
        upper.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
        lower.reverse().forEach(([a, b]) => ctx.lineTo(a, b));
        ctx.closePath();
        ctx.stroke();
      }
    }
    return { px, py };
  }

  function paint() {
    run.map = drawField();
    const { ctx } = sizeCanvas(draws);
    run.ctx = ctx;
    if (mode === "bimodal") {
      ctx.globalAlpha = 0.45;
      for (let c = 0; c < run.chains.length; c += 1) {
        ctx.fillStyle = BI.COLORS[c];
        const pts = run.chains[c].pts;
        for (let i = 0; i < pts.length; i += 2) {
          ctx.fillRect(run.map.px(pts[i]) - 1.1, run.map.py(pts[i + 1]) - 1.1, 2.2, 2.2);
        }
      }
    } else {
      ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--ink").trim();
      ctx.globalAlpha = 0.32;
      for (let i = 0; i < run.pts.length; i += 2) {
        ctx.fillRect(run.map.px(run.pts[i]) - 0.7, run.map.py(run.pts[i + 1]) - 0.7, 1.4, 1.4);
      }
    }
  }

  function start() {
    cancelAnimationFrame(frame);
    frame = 0;
    if (mode === "bimodal") {
      $("#d-k1").textContent = "Independent runs";
      $("#d-k2").textContent = "Pooled mean err";
      $("#d-k3").textContent = "Worst run err";
      $("#d-k4").textContent = "Per-run S(b, Std)";
      $("#bench-cap").textContent =
        "Four independent chains run on a 50/50 bimodal target: two get stuck in the left mode and two in the right. Averaging across runs hides the mistake and looks accurate, while apin grades each run alone and catches all four failures (0.000).";
      run = {
        steps: 0,
        done: false,
        map: null,
        ctx: null,
        chains: [-BI.MU, -BI.MU, BI.MU, BI.MU].map((cx) => ({
          cx,
          x: cx + 0.3 * gauss(),
          y: 0.3 * gauss(),
          sumX: 0,
          n: 0,
          pts: [],
        })),
      };
    } else {
      $("#d-k1").textContent = "Draws";
      $("#d-k2").textContent = "Accepted";
      $("#d-k3").textContent = "Error bound";
      $("#d-k4").textContent = "Standard rung";
      $("#bench-cap").textContent =
        "A single random-walk Metropolis chain exploring a curved banana posterior in your browser, passing the Standard rung once the 99.5% error bound drops below 0.10 posterior SD.";
      run = {
        map: null,
        ctx: null,
        pts: [],
        x: -3.4,
        y: 6.5,
        lp: banLogp(-3.4, 6.5),
        n: 0,
        acc: 0,
        sum: [0, 0],
        batchSum: [0, 0],
        batchMeans: [[], []],
        bound: null,
        verdict: "unproven",
        done: false,
      };
    }
    paint();
    report();
    if (still) finish();
    else resume();
  }

  function advanceBimodal(nSteps) {
    const r = run;
    r.ctx.globalAlpha = 0.45;
    for (let s = 0; s < nSteps && r.steps < BI.MAX_STEPS; s += 1) {
      r.steps += 1;
      for (let c = 0; c < r.chains.length; c += 1) {
        const ch = r.chains[c];
        // Local RWM stuck in its starting mode (cannot cross the deep valley between -3 and +3)
        const nx = ch.x + 0.45 * gauss();
        const ny = ch.y + 0.45 * gauss();
        const lpOld = -((ch.x - ch.cx) ** 2 + ch.y * ch.y) / (2 * BI.SIG * BI.SIG);
        const lpNew = -((nx - ch.cx) ** 2 + ny * ny) / (2 * BI.SIG * BI.SIG);
        if (Math.log(Math.random()) < lpNew - lpOld) {
          ch.x = nx;
          ch.y = ny;
        }
        ch.sumX += ch.x;
        ch.n += 1;
        if (r.steps % 4 === 0) {
          ch.pts.push(ch.x, ch.y);
          r.ctx.fillStyle = BI.COLORS[c];
          r.ctx.fillRect(r.map.px(ch.x) - 1.1, r.map.py(ch.y) - 1.1, 2.2, 2.2);
        }
      }
    }
    if (r.steps >= BI.MAX_STEPS) r.done = true;
  }

  function advanceBanana(steps) {
    const r = run;
    for (let i = 0; i < steps; i += 1) {
      const nx = r.x + BAN.STEP * gauss();
      const ny = r.y + BAN.STEP * gauss();
      const nlp = banLogp(nx, ny);
      if (Math.log(Math.random()) < nlp - r.lp) {
        r.x = nx;
        r.y = ny;
        r.lp = nlp;
        r.acc += 1;
      }
      r.n += 1;
      r.sum[0] += r.x;
      r.sum[1] += r.y;
      r.batchSum[0] += r.x;
      r.batchSum[1] += r.y;
      if (r.n % BAN.BATCH === 0) {
        r.batchMeans[0].push(r.batchSum[0] / BAN.BATCH);
        r.batchMeans[1].push(r.batchSum[1] / BAN.BATCH);
        r.batchSum = [0, 0];
      }
      if (r.n % 8 === 0) {
        r.pts.push(r.x, r.y);
        r.ctx.fillRect(r.map.px(r.x) - 0.7, r.map.py(r.y) - 0.7, 1.4, 1.4);
      }
    }
    const k = r.batchMeans[0].length;
    if (k >= 20) {
      let worst = 0;
      for (const d of [0, 1]) {
        const mean = r.sum[d] / r.n;
        const bm = r.batchMeans[d];
        const centre = bm.reduce((a, v) => a + v, 0) / k;
        const variance = bm.reduce((a, v) => a + (v - centre) ** 2, 0) / (k - 1);
        const mcse = Math.sqrt(variance / k);
        worst = Math.max(worst, (Math.abs(mean) + BAN.Z * mcse) / BAN.SD[d]);
      }
      r.bound = worst;
      if (worst < BAN.GATE) {
        r.verdict = "right";
        r.done = true;
      }
    }
    if (!r.done && r.n >= BAN.BUDGET) {
      r.verdict = "out";
      r.done = true;
    }
  }

  function report() {
    if (mode === "bimodal") {
      const r = run;
      const totalN = r.chains.reduce((a, c) => a + c.n, 0);
      const pooledMean = totalN ? r.chains.reduce((a, c) => a + c.sumX, 0) / totalN : 0;
      const pooledErr = Math.abs(pooledMean) / BI.TRUE_SD_X;
      const runErrs = r.chains.map((c) => (c.n ? Math.abs(c.sumX / c.n) / BI.TRUE_SD_X : 0));
      const worstRun = Math.max(...runErrs);
      const passedRuns = runErrs.filter((e) => e <= 0.1).length;
      $("#r-v1").textContent = `${r.chains.length} runs`;
      $("#r-v2").textContent = totalN ? pooledErr.toFixed(2) + " SD" : "—";
      $("#r-v3").textContent = totalN ? worstRun.toFixed(2) + " SD" : "—";
      $("#r-v4").textContent = totalN ? (passedRuns / r.chains.length).toFixed(3) : "—";
      $("#r-verdict").innerHTML =
        totalN < 80
          ? status("mute", "Sampling four independent chains…")
          : status("bad", `Pooled mean looks clean (${pooledErr.toFixed(2)} SD), but 0/4 runs pass -> S = 0.000`);
    } else {
      const r = run;
      $("#r-v1").textContent = fmt.int(r.n);
      $("#r-v2").textContent = r.n ? Math.round((r.acc / r.n) * 100) + "%" : "—";
      $("#r-v3").textContent = r.bound === null ? "—" : r.bound.toFixed(2) + " SD";
      $("#r-v4").textContent = "0.10 SD";
      $("#r-verdict").innerHTML =
        r.verdict === "right"
          ? status("good", `Passed Standard rung after ${fmt.int(r.n)} draws`)
          : r.verdict === "out"
            ? status("warn", "Did not reach 0.10 SD within budget")
            : status("mute", "Sampling curved posterior…");
    }
  }

  function finish() {
    while (!run.done) {
      if (mode === "bimodal") advanceBimodal(200);
      else advanceBanana(6000);
    }
    report();
  }

  function tick(now) {
    frame = 0;
    const dt = lastTime ? Math.min(now - lastTime, 50) : 16.7;
    lastTime = now;
    if (mode === "bimodal") advanceBimodal(Math.max(2, Math.round((14 * dt) / 16.7)));
    else advanceBanana(Math.max(10, Math.round((140 * dt) / 16.7)));
    report();
    resume();
  }

  function resume() {
    if (frame || !visible || document.hidden || !run || run.done) return;
    lastTime = 0;
    frame = requestAnimationFrame(tick);
  }

  function pause() {
    cancelAnimationFrame(frame);
    frame = 0;
  }

  document.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-demo]");
    if (!btn) return;
    const next = btn.getAttribute("data-demo");
    if (next === mode) return;
    mode = next;
    document.querySelectorAll("[data-demo]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    start();
  });

  $("#r-again").addEventListener("click", start);
  apin.onTheme(() => run && paint());
  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => run && paint(), 200);
  });
  document.addEventListener("visibilitychange", () => (document.hidden ? pause() : resume()));

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(
      (entries) => {
        visible = entries[0].isIntersecting;
        if (!visible) pause();
        else if (!run) start();
        else resume();
      },
      { threshold: 0.2 }
    ).observe(draws);
  } else {
    visible = true;
    start();
  }
})();
