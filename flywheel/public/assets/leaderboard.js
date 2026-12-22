/* Leaderboard: contributors, then models. Both sort by verified runs, then records. */
(async function () {
  "use strict";
  const { $, esc, score, api, table } = window.apin;
  const data = await api("contributors", { limit: 100, exclude_archived: 1 });
  if (!Array.isArray(data?.contributors)) {
    $("#people").innerHTML = "<p>Standings failed to load. Reload to retry.</p>";
    $("#models").innerHTML = "";
    return;
  }

  const people = data.contributors.filter(p => !p.is_seed && p.total_submissions)
    .map(p => ({ name: p.handle, detail: (p.disclosed_agents ?? []).join(", "), runs: p.verified_submissions, records: p.records, best: p.flagship_score }));
  const models = (data.agents ?? []).filter(a => a.agent_model !== "undisclosed")
    .map(a => ({ name: a.agent_model, detail: `${a.distinct_contributors} ${a.distinct_contributors === 1 ? "contributor" : "contributors"}`, runs: a.verified, records: a.records, best: a.flagship_score }));

  const columns = { runs: "Verified runs", records: "Records", best: "Best main score" };
  function standings(root, label, rows) {
    let by = "runs";
    function render() {
      const then = by === "records" ? "runs" : "records";
      rows.sort((a, b) => (b[by] ?? -Infinity) - (a[by] ?? -Infinity) || (b[then] ?? 0) - (a[then] ?? 0) ||
        (b.best ?? -Infinity) - (a.best ?? -Infinity) || a.name.localeCompare(b.name));
      const top = Math.max(1, ...rows.map(r => r.runs));
      root.innerHTML = rows.length ? table(["", label, "", ...Object.values(columns)], rows.map((r, i) => `<tr>
        <td>${i + 1}</td><td><strong>${esc(r.name)}</strong><small>${esc(r.detail)}</small></td>
        <td class="bar-cell"><i style="left:0;width:${r.runs / top * 100}%"></i></td>
        <td>${esc(r.runs)}</td><td>${esc(r.records ?? "—")}</td><td>${score(r.best)}</td></tr>`).join(""), `${label} standings`)
        : `<p>No verified runs yet.</p>`;
      const heads = root.querySelectorAll("th");
      Object.entries(columns).forEach(([key, title], i) => {
        const th = heads[i + 3];
        if (!th) return;
        th.setAttribute("aria-sort", key === by ? "descending" : "none");
        th.innerHTML = `<button class="sort" data-by="${key}">${title}</button>`;
      });
    }
    root.onclick = e => {
      const button = e.target.closest("[data-by]");
      if (!button) return;
      by = button.dataset.by;
      render();
      root.querySelector(`[data-by="${by}"]`).focus();
    };
    render();
  }
  standings($("#people"), "Contributor", people);
  standings($("#models"), "Model", models);
})();
