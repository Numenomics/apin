"use strict";

function EvalCharts({ esc, label, fmt }) {
  const { engineName, measure, standing, outcome, versionMeasure, versionStanding } = EvalResults;
  const ink = "var(--ink)",
    green = "var(--green)",
    sub = "var(--sub)";
  const line = (x, y, x2, y2, color = "var(--fine)", width = 1) =>
    `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}"/>`;
  const text = (x, y, value, anchor = "start", color = sub) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}">${esc(value)}</text>`;
  const mark = (x, y, size, color) =>
    `<path d="M${x} ${y - size}l${size} ${size} -${size} ${size} -${size} -${size}Z" fill="${color}" stroke="var(--paper)" stroke-width=".7"/>`;
  function size(svg, h) {
    const w = svg.clientWidth;
    svg.dataset.width = w;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("height", h);
    return w;
  }

  function scatter(svg, row, selected) {
    const points = Object.entries(row.methods)
      .filter(([, m]) => outcome(m, "elpd") === "ok" && outcome(m, "ece") === "ok")
      .map(([id, m]) => ({ id, elpd: measure(m, "elpd"), ece: measure(m, "ece") }))
      .sort((a, b) => a.ece - b.ece);
    const h = 202,
      w = size(svg, h),
      left = 55,
      right = w - 180,
      top = 17,
      bottom = h - 32;
    if (!points.length) {
      svg.innerHTML = text(4, 24, "No held-out predictions.");
      return;
    }
    const scores = points.map((p) => p.elpd),
      lo = Math.min(...scores),
      hi = Math.max(...scores);
    const pad = Math.max(0.02, (hi - lo) * 0.06);
    const max = Math.max(0.001, ...points.map((p) => p.ece)) * 1.07;
    const x = (v) => left + ((right - left) * (v - lo + pad)) / (hi - lo + 2 * pad);
    const y = (v) => top + ((bottom - top) * v) / max;
    let out = text(5, 12, "ECE ↓") + text(right + 26, 12, "Engine");
    for (let i = 0; i <= 12; i++) {
      const v = lo - pad + ((hi - lo + 2 * pad) * i) / 12,
        c = (max * i) / 12;
      const color = i % 3 ? "var(--fine)" : "var(--rule)";
      out += line(x(v), top, x(v), bottom, color) + line(left, y(c), right, y(c), color);
      if (i % 3 === 0)
        out +=
          text(x(v), bottom + 16, v.toFixed(2), "middle") + text(left - 8, y(c) + 4, c.toFixed(3), "end");
    }
    out += text((left + right) / 2, h - 1, "ELPD ↑", "middle");
    // Keep labels outside the data region even for nearly coincident scores.
    points.forEach((p, i) => {
      const px = x(p.elpd),
        py = y(p.ece),
        ly = top + ((i + 0.5) * (bottom - top)) / points.length;
      const color = p.id === selected ? ink : green;
      out += `<g class="point ${p.id === selected ? "pinned" : ""}"><title>${esc(engineName(p.id))} · ELPD ${p.elpd.toFixed(4)} · ECE ${p.ece.toFixed(4)}</title>
        <path d="M${px} ${py}H${right}L${right + 20} ${ly}" stroke="${color}" fill="none" opacity=".48" />
        ${text(right + 25, ly + 4, engineName(p.id), "start", color)}
        ${p.id === "numenomics" ? mark(px, py, 6, color) : `<circle cx="${px}" cy="${py}" r="${p.id === selected ? 5 : 3.7}" fill="${color}" stroke="var(--paper)"/>`}</g>`;
    });
    svg.innerHTML = out;
  }

  function strip(svg, rows, ids, key) {
    const ranked = standing(rows, ids, key);
    const logScale = isLogScale(key);
    const step = 20,
      height = step * ids.length + 21,
      w = size(svg, height);
    const left = 150,
      right = w - 198,
      top = 18;
    const rawVals = ranked
      .flatMap((a) => a.cells.filter((m) => outcome(m) === "ok" || outcome(m, key) === "ok").map((m) => measure(m, key)))
      .filter((v) => Number.isFinite(v) && (!logScale || v > 0));
    let x, ticks;
    if (logScale) {
      const start = Math.floor(Math.log10(Math.min(0.1, ...(rawVals.length ? rawVals : [0.1]))));
      const end = Math.ceil(Math.log10(Math.max(10, ...(rawVals.length ? rawVals : [10]))));
      x = (v) => left + ((Math.log10(v) - start) / (end - start || 1)) * (right - left);
      ticks = [];
      for (let d = start; d <= end; d++) ticks.push({ v: 10 ** d, label: String(10 ** d), major: true, d, end });
    } else {
      const minV = rawVals.length ? Math.min(...rawVals) : 0;
      const maxV = rawVals.length ? Math.max(...rawVals) : 1;
      const lo = key === "coverage_90" ? 0 : key === "ref_c2st" ? 0.5 : minV - Math.max(0.05, (maxV - minV) * 0.06);
      const hi = key === "coverage_90" || key === "ref_c2st" ? 1 : maxV + Math.max(0.05, (maxV - minV) * 0.06);
      x = (v) => left + ((v - lo) / (hi - lo || 1)) * (right - left);
      ticks = Array.from({ length: 5 }, (_, i) => {
        const v = lo + ((hi - lo) * i) / 4;
        return { v, label: fmt(v, key), major: true };
      });
    }
    const cols = [w - 127, w - 47, w - 8];
    const numbers = (y, entries, color) => entries.map((v, i) => text(cols[i], y, v, "end", color)).join("");
    let out = text(4, 13, "Engine") + numbers(13, ["Median", "Measured"]);
    for (const t of ticks) {
      const px = x(t.v);
      out += line(px, top, px, height, "var(--rule)") + text(px, 13, t.label, "middle");
      if (logScale && t.d < t.end) {
        for (let j = 2; j < 10; j++) {
          const mx = x(j * 10 ** t.d);
          out += line(mx, top, mx, height, "var(--fine)", 0.65);
        }
      }
    }
    if (key === "coverage_90") {
      const nom = x(0.9);
      out += line(nom, top, nom, height, "var(--num-blue)", 1.2);
    }
    ranked.forEach((a, i) => {
      const y = top + (i + 0.5) * step,
        isHero =
          a.id === "numenomics" ||
          a.id === "prism" ||
          a.id === "prism_raw" ||
          a.id === "NumenomicsPFN" ||
          a.id === "NumenomicsPFNAuto" ||
          a.id === "NumenomicsPFNDyadic",
        color = a.id.startsWith("prism") ? "var(--num-blue)" : isHero ? green : ink;
      const isPfnInf = (m) =>
        Boolean(m?.pfn && ((key === "joint_nll" && m.joint_nll_infinite) || (key === "excess_nll" && m.excess_nll_infinite)));
      const missing = a.median == null;
      const name = engineName(a.id);
      const q = (v) => fmt(v, key);
      const absent = key === "ref_c2st" && !rawVals.length ? "No ref" : key === "heldout_log_q" ? "No density" : "Unavailable";
      out += `<g class="plot-row" role="button" tabindex="0" data-engine="${esc(a.id)}" aria-label="Show ${esc(name)}">
        <title>${esc(name)} · ${missing ? absent : "IQR " + q(a.q1) + " to " + q(a.q3)}</title>
        <rect x="0" y="${y - 10}" width="${w}" height="20" fill="${isHero ? "var(--sel)" : "transparent"}"/>`;
      out +=
        text(4, y + 4, name, "start", color) +
        numbers(y + 4, [missing ? "–" : q(a.median), a.measured + "/" + rows.length], color) +
        line(left, y, right, y);
      const edge = (v) =>
        v == null
          ? left - 13
          : !Number.isFinite(v)
            ? v > 0
              ? right + 12
              : left - 13
            : logScale && v <= 0
              ? left - 13
              : Math.max(left - 13, Math.min(right + 12, x(v)));
      if (missing) out += text(left + 6, y + 4, absent);
      else if (a.q1 != null && a.q3 != null) {
        const lo = edge(a.q1),
          hi = edge(a.q3);
        if (hi >= left && lo <= right)
          out += line(Math.max(left, lo), y, Math.min(right, hi), y, "var(--line)", 3);
        out += line(lo, y - 3, lo, y + 3, sub) + line(hi, y - 3, hi, y + 3, sub);
      }
      a.cells.forEach((m, j) => {
        if (outcome(m) !== "ok" && outcome(m, key) !== "ok") return;
        const value = isPfnInf(m) ? Infinity : measure(m, key);
        if (value == null) return;
        const px = edge(value);
        out += "<g><title>" + esc(label(rows[j]) + " · " + q(value)) + "</title>" +
          line(px, y - 4.5, px, y + 4.5, color, 1.35) + "</g>";
      });
      if (!missing) out += mark(edge(a.median), y, 5, color);
      out += "</g>";
    });
    svg.innerHTML = out;
  }
  function forest(rows, selected) {
    const pairs = rows.map((r) => r.paired).filter(Boolean);
    if (!pairs.length) return "";
    const count = pairs.filter((p) => p.outcome !== "estimate").length;
    const max = Math.max(0.001, ...pairs.flatMap((p) => [p.mean, p.low, p.high].map(Math.abs)));
    const unit = 10 ** Math.floor(Math.log10(max));
    const extent = Math.ceil(max / unit * 2) * unit / 2;
    const x = (v) => 50 + 50 * v / extent;
    const signed = (v) => (v < 0 ? "−" : v > 0 ? "+" : "") + fmt(Math.abs(v), "delta");
    const result = { win: "PFN lower", loss: "TabPFN lower", overlap: "Includes zero", estimate: "No interval" };
    const body = rows.map((r) => {
      const pair = r.paired;
      const ci = pair?.low != null;
      const range = ci ? `[${signed(pair.low)}, ${signed(pair.high)}]` : "–";
      const line = ci ? `<i style="left:${x(pair.low)}%;width:${x(pair.high) - x(pair.low)}%"></i>` : "";
      const dot = pair ? `<b style="left:${x(pair.mean)}%"></b>` : "";
      return `<button class="forest-row ${pair?.outcome ?? ""}" data-target="${esc(r.target)}"
        aria-pressed="${r.target === selected}">
        <span>${esc(label(r))}</span>
        <span class="interval" aria-hidden="true">${line}${dot}</span>
        <strong>${pair ? signed(pair.mean) : "–"}</strong>
        <span class="ci">${range}</span>
        <span class="verdict">${pair ? result[pair.outcome] : "No pair"}</span>
      </button>`;
    }).join("");
    const name = rows[0].track === "blind" ? "PFN Auto" : "PFN v2";
    return `<section class="forest" aria-label="Paired energy score differences from native TabPFN v2">
      <div class="heading"><h2>Energy score difference vs native TabPFN v2</h2>
      <span class="caption">${name} − TabPFN v2. Negative values favor ${name}.</span></div>
      <div class="forest-row forest-head"><span>Family</span>
        <span class="forest-axis"><span>−${extent}</span><b>0</b><span>+${extent}</span></span>
        <span>Difference</span><span class="ci">Paired 95% CI</span><span>Result</span></div>
      ${body}
      <p class="caption">${count ? "Intervals that include zero do not distinguish the two methods at the 95% level." : ""}
      ${count < pairs.length ? "Open points show differences of reported means. No paired interval was exported for those families." : ""}</p>
    </section>`;
  }

  function riskForest(data) {
    const pairs = data.filter(({ m }) => Number.isFinite(m?.paired_risk?.mean_diff));
    if (!pairs.length) return "";
    const extent = Math.max(1e-12, ...pairs.flatMap(({ m: { paired_risk: p } }) =>
      [p.mean_diff, p.ci95_low, p.ci95_high].filter(Number.isFinite).map(Math.abs)));
    const x = (v) => 50 + 50 * v / extent;
    const body = pairs.map(({ id, m: { paired_risk: p } }) => {
      const ci = Number.isFinite(p.ci95_low) && Number.isFinite(p.ci95_high);
      const bar = ci ? `<i style="left:${x(p.ci95_low)}%;width:${x(p.ci95_high) - x(p.ci95_low)}%"></i>` : "";
      const range = ci ? `[${fmt(p.ci95_low)}, ${fmt(p.ci95_high)}]` : "—";
      return `<div class="forest-row overlap"><span>${esc(engineName(id))}</span>
        <span class="interval" aria-hidden="true">${bar}<b style="left:${x(p.mean_diff)}%"></b></span>
        <strong>${fmt(p.mean_diff)}</strong><span class="ci">${range}</span><span>${esc(p.n_blocks)}</span></div>`;
    }).join("");
    return `<section class="forest"><div class="heading"><h2>Paired risk contrasts</h2>
      <span class="caption">Numenomics − peer, averaged over functionals. Negative values favor Numenomics.</span></div>
      <div class="forest-row forest-head"><span>Peer</span><span class="forest-axis"><span>−${fmt(extent)}</span>
      <b>0</b><span>+${fmt(extent)}</span></span><span>Difference</span><span class="ci">95% t interval</span>
      <span>Blocks</span></div>${body}</section>`;
  }
  function versionStrip(svg, rows, versions, key, latestId) {
    if (!svg) return;
    const ids = versions.map((v) => v.id);
    const ranked = versionStanding(rows, ids, key);
    const logScale = isLogScale(key);
    const step = 22,
      height = step * ids.length + 24,
      w = size(svg, height);
    const left = 112,
      right = w - 186,
      top = 18;
    const nutVals = rows
      .map((r) => versionMeasure(r.nutpie, key))
      .filter((v) => v != null && (!logScale || v > 0))
      .sort((a, b) => a - b);
    const nutMed = nutVals.length
      ? nutVals.length % 2
        ? nutVals[nutVals.length >> 1]
        : (nutVals[(nutVals.length >> 1) - 1] + nutVals[nutVals.length >> 1]) / 2
      : null;
    const rawVals = [
      ...ranked.flatMap((a) => a.cells.map((c) => versionMeasure(c, key))),
      ...(nutMed != null ? [nutMed] : []),
    ].filter((v) => Number.isFinite(v) && (!logScale || v > 0));
    let x, ticks;
    if (logScale) {
      const start = Math.floor(Math.log10(Math.min(0.1, ...(rawVals.length ? rawVals : [0.1]))));
      const end = Math.ceil(Math.log10(Math.max(10, ...(rawVals.length ? rawVals : [10]))));
      x = (v) => left + ((Math.log10(v) - start) / (end - start || 1)) * (right - left);
      ticks = [];
      for (let d = start; d <= end; d++) {
        const val = 10 ** d;
        ticks.push({ v: val, label: d >= 4 ? `1e${d}` : String(val), major: true, d, end });
      }
    } else {
      const minV = rawVals.length ? Math.min(...rawVals) : 0;
      const maxV = rawVals.length ? Math.max(...rawVals) : 1;
      const lo = minV - Math.max(0.05, (maxV - minV) * 0.06);
      const hi = maxV + Math.max(0.05, (maxV - minV) * 0.06);
      x = (v) => left + ((v - lo) / (hi - lo || 1)) * (right - left);
      ticks = Array.from({ length: 5 }, (_, i) => {
        const v = lo + ((hi - lo) * i) / 4;
        return { v, label: fmt(v, key), major: true };
      });
    }
    const cols = [w - 92, w - 8];
    const numbers = (y, entries, color) => entries.map((v, i) => text(cols[i], y, v, "end", color)).join("");
    let out = text(4, 13, "Version") + numbers(13, ["Median", "OK"]);
    for (const t of ticks) {
      const px = x(t.v);
      out += line(px, top, px, height, "var(--rule)") + text(px, 13, t.label, "middle");
      if (logScale && t.d < t.end) {
        for (let j = 2; j < 10; j++) {
          const mx = x(j * 10 ** t.d);
          out += line(mx, top, mx, height, "var(--fine)", 0.65);
        }
      }
    }
    if (nutMed != null) {
      const nx = Math.max(left, Math.min(right, x(nutMed)));
      out += `<line x1="${nx}" y1="${top}" x2="${nx}" y2="${height}" stroke="var(--num-blue)" stroke-width="1.25" stroke-dasharray="3 3"/>`;
    }
    const edge = (v) =>
      v == null || !Number.isFinite(v) || (logScale && v <= 0)
        ? left - 12
        : Math.max(left - 12, Math.min(right + 12, x(v)));
    ranked.forEach((a, i) => {
      const y = top + (i + 0.5) * step;
      const isLatest = a.id === latestId;
      const color = isLatest ? green : ink;
      const q = (v) => fmt(v, key);
      out += `<g class="plot-row" role="button" tabindex="0" data-ver="${esc(a.id)}" aria-label="Select Cascade ${esc(a.id)}">
        <title>Cascade ${esc(a.id)} · ${a.median == null ? "No measured targets" : "Median " + q(a.median) + " (IQR " + q(a.q1) + " to " + q(a.q3) + ")"}</title>
        <rect x="0" y="${y - 11}" width="${w}" height="22" fill="${isLatest ? "var(--sel)" : "transparent"}"/>`;
      out +=
        text(4, y + 4, a.id, "start", color) +
        numbers(y + 4, [a.median == null ? "–" : q(a.median), `${a.ok}/${rows.length}`], color) +
        line(left, y, right, y);
      if (a.q1 != null && a.q3 != null) {
        const lo = edge(a.q1),
          hi = edge(a.q3);
        if (hi >= left && lo <= right)
          out += line(Math.max(left, lo), y, Math.min(right, hi), y, "var(--line)", 3);
        out += line(lo, y - 3, lo, y + 3, sub) + line(hi, y - 3, hi, y + 3, sub);
      }
      a.cells.forEach((c, j) => {
        const val = versionMeasure(c, key);
        if (val == null) return;
        const px = edge(val);
        out += `<g><title>${esc(label(rows[j]) + " (" + rows[j].lane + ") · " + q(val))}</title>${line(px, y - 4.5, px, y + 4.5, color, 1.35)}</g>`;
      });
      if (a.median != null) out += mark(edge(a.median), y, 5, color);
      out += "</g>";
    });
    svg.innerHTML = out;
  }

  function isLogScale(key) {
    return ["energy_score", "infer_ms", "bias_ess", "debiased_bias_ess", "bias_ess_per_s",
      "bias_ess_per_1k_evals", "wall_s", "evals"].includes(key);
  }

  return { strip, versionStrip, scatter, forest, riskForest, isLogScale };
}
