/* Overview: the main challenge record chart and one small record chart per public target. */
(async function () {
  "use strict";
  const {
    $, BOARDS, flagship, esc, viewKey, params, formatPrimary, describeView, methodLabel, isSeed, isWhiteBox,
    verified, rank, snapshot, mainRuns, targetRuns, progression, partition, chart, miniChart, inspectSubmission,
  } = window.apin;

  const [runs, saved, overview] = await Promise.all([mainRuns(), snapshot(), window.apin.api("overview", { provenance: "all" })]);
  const references = view => (saved?.runs ?? []).filter(r => viewKey(r) === viewKey(view));
  const main = $("#main-chart"), grid = $("#records-grid");
  const part = partition([...references(flagship), ...(runs ?? []).filter(r => !isSeed(r))]);

  if (!part.records.length) {
    main.innerHTML = runs ? "<p>No verified runs yet.</p>"
      : "<p>Live runs failed to load. Reload to retry.</p>";
    grid.innerHTML = "";
    return;
  }
  const { best } = part;
  const note = $("#main-note");
  note.innerHTML = `Record: <strong>${formatPrimary(flagship, best.primary_score)}</strong>, ${esc(best.method)} by ${esc(best.author)}.`;
  note.hidden = false;
  chart(main, flagship, part, id => inspectSubmission(id, part.runs, flagship));

  // Runs sent straight to a target board count too. Fetch only boards that have any.
  const direct = new Map(await Promise.all((overview?.views ?? [])
    .filter(v => v.arena === "posterior" && v.hardware_profile === "cpu-1" && v.suite !== "frontier" &&
      (v.top ?? []).some(r => !isSeed(r)))
    .map(async v => [v.suite, (await progression(v) ?? []).filter(r => !isSeed(r))])));

  grid.innerHTML = BOARDS.filter(b => !b.is_generalist).map(({ suite }) => {
    const view = { ...flagship, suite };
    const target = partition([...targetRuns(suite, runs), ...(direct.get(suite) ?? [])]);
    const [name, dim] = describeView(view);
    const reference = references(view).filter(r => verified(r) && !isWhiteBox(r)).sort(rank)[0];
    const top = target.best;
    return `<a class="record" href="/challenges/#${new URLSearchParams(params(view))}">
      <h3>${esc(name)}</h3><strong>${top ? formatPrimary(view, top.primary_score) : "—"}</strong>
      <small>${esc(dim)}</small><small>${top ? esc(top.author) : ""}</small>
      ${top ? miniChart(target, reference) : '<p class="empty">No verified runs yet</p>'}
      <small class="versus">${reference ? `Reference ${formatPrimary(view, reference.primary_score)}, ${esc(methodLabel(reference.method).replace(" (black-box)", ""))}` : "No one-core reference"}</small></a>`;
  }).join("");
})();
