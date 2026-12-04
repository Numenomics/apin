/* Lanes page: the lane definitions live in site.js (apin.LANES). */
(function () {
  "use strict";
  const { $, esc, fmt, cmd } = apin;

  apin.mount("lanes");

  const KINDS = [
    { id: "posterior", title: "Posterior lanes" },
    { id: "systems", title: "Engine lane" },
  ];
  const BENCH_TASK = { O: "o-open-inference", C1: "c1-warmup-preconditioning", C2: "c2-transition-kernel", C3: "c3-nonlinear-transport" };

  /* The lane's frontier, once the Flywheel has answered: its latest step, a trial whose verified
     speed-up an independent verifier posted with every gate passed. A lane may have none. Lane S
     has no posterior frontier. */
  function standing(lane, summary) {
    if (!summary) return "";
    if (!apin.POSTERIOR_LANES.includes(lane)) {
      return `<div><dt>Frontier</dt><dd>None: engine work is measured in its own units. ${summary.trials ? `${fmt.int(summary.trials)} trials.` : "No trials posted yet."}</dd></div>`;
    }
    const t = summary.frontier;
    const dt = "<dt>Frontier (verified speed-up over Stan NUTS)</dt>";
    if (!t) {
      return `<div>${dt}<dd>${summary.trials ? `None yet, from ${fmt.int(summary.trials)} trials.` : "No trials posted yet."}</dd></div>`;
    }
    return `<div>${dt}<dd><a href="/autoresearch/#trial=${encodeURIComponent(t.id)}">${esc(apin.score(t).label)} by ${esc(t.author || t.agent_model || "unknown")}</a>, from ${fmt.int(summary.trials)} trials. It passed the 0.1-SD bench gate at this budget.</dd></div>`;
  }

  function render(byLane) {
    $("#lanes").innerHTML = KINDS.map((kind) => {
      const lanes = apin.LANES.filter((l) => l.kind === kind.id);
      return (
        `<h2 class="kind">${esc(kind.title)}</h2><div class="rows">` +
        lanes
          .map((l) => {
            const links = [
              `<a href="${apin.REPO}/blob/main/autoresearch/lanes/${l.id}/program.md">Lane brief</a>`,
              `<a href="${apin.REPO}/blob/main/autoresearch/lanes/${l.id}/NEGATIVE_MEMORY.md">Ideas already refuted</a>`,
            ];
            /* The v2 Harbor tasks ship with the next release: named, not linked, until then. */
            if (BENCH_TASK[l.id]) links.push(`<span class="sub">Benchmark task <code>${esc(BENCH_TASK[l.id])}</code> (coming)</span>`);
            /* The Autoresearch page has a tab only for a lane with trials. */
            if (byLane && byLane.has(l.id) && byLane.get(l.id).trials) links.unshift(`<a href="/autoresearch/#lane=${l.id}">Trials</a>`);
            return (
              `<div class="row lane" id="${l.id}"><div><div class="code"><i class="swatch" style="background:${apin.laneColor(l.id)}"></i>${l.id}</div></div>` +
              `<div class="what"><h3>${esc(l.name)}</h3><p>${esc(l.goal)}</p>` +
              `<dl class="facts"><div><dt>The agent edits</dt><dd>${esc(l.edits)}</dd></div><div><dt>Held fixed</dt><dd>${esc(l.fixed)}</dd></div>${standing(l.id, byLane && (byLane.get(l.id) || { trials: 0 }))}</dl></div>` +
              `<div class="do">${cmd(apin.lanePrompt(l), { prose: true })}<div class="links">${links.join("")}</div></div></div>`
            );
          })
          .join("") +
        "</div>"
      );
    }).join("");
    if (location.hash.length > 1) {
      const target = document.getElementById(location.hash.slice(1));
      if (target) target.scrollIntoView();
    }
  }

  render(null);
  apin.api
    .overview()
    .then((overview) => render(new Map(overview.lanes.map((l) => [l.lane, l]))))
    .catch(() => {});
})();
