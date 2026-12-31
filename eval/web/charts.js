"use strict";

/* Every plot on the page is a row of marks on one shared horizontal scale.
 * scale() chooses the scale for a measure, axis() labels it and dots() draws a
 * row. forest() and riskForest() show paired differences around zero. */
function EvalCharts({ esc, label, fmt }) {
  const { engineName, pairedRisk } = EvalResults;

  // Fixed log ranges keep an axis still while the reader changes suite or lane.
  // Measures without one take their range from the data.
  const logRange = {
    bias_ess: [-1, 3.65],
    bias_ess_per_s: [-2, 5],
    bias_ess_per_1k_evals: [-3, 3],
  };
  const logKeys = ["energy_score", "marginal_crps", "total_wall_k1000_s", "infer_ms", "ratio"];
  // Durations (in seconds) and memory (in MB) read better at round units than at powers of ten.
  const time = { range: [-2, 3], ticks: [0.0001, 0.001, 0.01, 0.1, 1, 10, 60, 600, 3600, 36000] };
  const units = {
    time_to_400_min_ess_warm_s: time, time_to_400_min_ess_cold_s: time, time_to_400_bias_ess_s: time,
    max_rss_mb: { range: [1.5, 4.5], ticks: [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144] },
  };
  const signedLogKeys = ["heldout_log_q", "joint_nll", "marginal_nll"];
  const fixed = { ref_c2st: [0.5, 1], coverage_90: [0, 1] };
  const signedLog = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));
  const power = (d) => d >= 0 ? (10 ** d).toLocaleString("en-US") : (10 ** d).toFixed(-d);
  const range = (from, to) => Array.from({ length: Math.max(0, to - from + 1) }, (_, i) => from + i);

  function scale(key, observed) {
    const values = observed.filter(Number.isFinite);
    let to, lo, hi, ticks;
    if (units[key]) {
      to = (v) => Math.log10(Math.max(v, 1e-12));
      const seen = values.filter((v) => v > 0).map(to);
      [lo, hi] = units[key].range;
      lo = Math.min(lo, ...seen);
      hi = Math.max(hi, ...seen);
      ticks = units[key].ticks.filter((v) => to(v) >= lo && to(v) <= hi).map((v) => ({ v, text: fmt(v, key, true) }));
    } else if (logRange[key] || logKeys.includes(key)) {
      to = (v) => Math.log10(Math.max(v, 1e-12));
      const seen = values.filter((v) => v > 0).map(to);
      [lo, hi] = logRange[key] ?? [Infinity, -Infinity];
      lo = Math.min(lo, Math.floor(Math.min(...seen, 0)));
      hi = Math.max(hi, logRange[key] ? Math.max(...seen, 0) : Math.ceil(Math.max(...seen, 0)));
      ticks = range(Math.ceil(lo), Math.floor(hi)).map((d) => ({ v: 10 ** d, text: power(d) }));
    } else if (signedLogKeys.includes(key)) {
      to = signedLog;
      const top = (sign) => Math.max(0, ...values.filter((v) => v * sign > 0).map((v) => Math.ceil(Math.log10(1 + Math.abs(v)))));
      lo = -top(-1);
      hi = Math.max(top(1), lo + 1);
      ticks = [...range(1, -lo).map((d) => -(10 ** d)).reverse(), 0, ...range(1, hi).map((d) => 10 ** d)]
        .map((v) => ({ v, text: v.toLocaleString("en-US").replace("-", "−") }));
    } else {
      to = (v) => v;
      [lo, hi] = fixed[key] ?? [Math.min(0, ...values), Math.max(0, ...values)];
      const raw = (hi - lo || 1) / 5, unit = 10 ** Math.floor(Math.log10(raw));
      const step = [1, 2, 5, 10].map((k) => k * unit).find((k) => k >= raw);
      if (!fixed[key]) [lo, hi] = [Math.floor(lo / step) * step, Math.ceil(hi / step) * step || step];
      ticks = range(Math.ceil(lo / step - 1e-9), Math.floor(hi / step + 1e-9))
        .map((i) => ({ v: i * step, text: String(+(i * step).toPrecision(6)).replace("-", "−") }));
    }
    const x = (v) => v === Infinity ? 100 : v === -Infinity ? 0
      : Math.max(0, Math.min(100, 100 * (to(v) - lo) / (hi - lo || 1)));
    return { x, ticks: ticks.map((t) => ({ ...t, x: x(t.v) })) };
  }

  function axis({ ticks }) {
    const every = Math.ceil(ticks.length / 7);
    const zero = Math.max(0, ticks.findIndex((t) => t.v === 0 || t.v === 1));
    return `<div class="axis plot-cell" aria-hidden="true">${ticks.map((t, i) => (i - zero) % every ? ""
      : `<span${t.x < 3 ? ' class="edge"' : ""} style="left:${t.x}%">${t.text}</span>`).join("")}</div>`;
  }

  /* marks: [{ kind, value, title, alt }]. alt draws a second, round mark joined
   * to the first, for a second estimate of the same quantity. */
  function dots({ x, ticks }, marks, target) {
    const grid = ticks.map((t) => `<i class="grid" style="left:${t.x}%"></i>`).join("");
    const line = target == null ? "" : `<i class="grid target" style="left:${x(target)}%"></i>`;
    const drawn = marks.filter((m) => m.value != null).map((m) => {
      const at = x(m.value), alt = m.alt == null ? null : x(m.alt);
      return (alt == null ? "" : `<i class="join" style="left:${Math.min(at, alt)}%;width:${Math.abs(at - alt)}%"></i>
        <i class="mark ring" style="left:${alt}%"></i>`) +
        `<i class="mark ${m.kind}"${m.title ? ` title="${esc(m.title)}"` : ""} style="left:${at}%"></i>`;
    }).join("");
    return `<div class="plot plot-cell" aria-hidden="true">${grid}${line}${drawn}</div>`;
  }

  const signed = (v, format) => (v < 0 ? "−" : v > 0 ? "+" : "") + format(Math.abs(v));
  const numeric = Number.isFinite;

  // items: [{ name, mean, low, high, note, result, target }]
  function differences(items, { format, columns }) {
    const largest = Math.max(1e-12, ...items.flatMap((d) => [d.mean, d.low, d.high].filter(numeric).map(Math.abs)));
    const unit = 10 ** Math.floor(Math.log10(largest));
    const extent = Math.ceil(largest / unit * 2) * unit / 2;
    const x = (v) => 50 + 50 * v / extent;
    const edge = String(+extent.toPrecision(3));
    const body = items.map((d) => {
      const ci = numeric(d.low) && numeric(d.high);
      const bar = ci ? `<i style="left:${x(d.low)}%;width:${x(d.high) - x(d.low)}%"></i>` : "";
      return `<div class="forest-row ${d.result ?? ""}">
        <span>${d.target ? `<button data-model="${esc(d.target)}">${esc(d.name)}</button>` : esc(d.name)}</span>
        <span class="interval" aria-hidden="true">${bar}${numeric(d.mean) ? `<b class="${ci ? "" : "open"}" style="left:${x(d.mean)}%"></b>` : ""}</span>
        <span>${numeric(d.mean) ? signed(d.mean, format) : "–"}</span>
        <span class="ci">${ci ? `${signed(d.low, format)} to ${signed(d.high, format)}` : "–"}</span>
        <span class="verdict">${esc(d.note)}</span></div>`;
    }).join("");
    return `<div class="forest"><div class="forest-row forest-head"><span>${columns[0]}</span>
      <span class="forest-axis" aria-hidden="true"><span>−${edge}</span><b>0</b><span>+${edge}</span></span>
      <span>Difference</span><span class="ci">95% interval</span><span class="verdict">${columns[1]}</span></div>${body}</div>`;
  }

  function forest(rows) {
    if (!rows.some((r) => r.paired)) return "";
    const own = rows[0].track === "blind" ? "PFN Auto" : "PFN v2";
    const verdict = { win: own + " better", loss: "TabPFN better", overlap: "Not separated", estimate: "No interval" };
    return differences(rows.map((r) => ({
      name: label(r), target: r.target, mean: r.paired?.mean, low: r.paired?.low, high: r.paired?.high,
      result: r.paired?.outcome, note: r.paired ? verdict[r.paired.outcome] : "No pair",
    })), { format: (v) => fmt(v, "difference"), columns: ["Model", "Result"] });
  }

  function riskForest(row) {
    const items = Object.keys(row.methods).flatMap((id) => {
      const p = pairedRisk(row, id);
      return p ? [{ name: engineName(id), mean: p.mean_diff, low: p.ci95_low, high: p.ci95_high, note: p.n_blocks ?? "–" }] : [];
    });
    return items.length ? differences(items, { format: (v) => fmt(v, "risk"), columns: ["Sampler", "Runs"] }) : "";
  }

  return { scale, axis, dots, forest, riskForest };
}
