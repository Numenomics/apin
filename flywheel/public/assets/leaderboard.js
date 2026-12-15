(function () {
  "use strict";
  const {
    $, flagship, esc, score, viewKey, params, isOpen, archived, lower, verified,
    metricLabel, beats, rank, groupBy, api, snapshot, table, switchButtons,
  } = window.apin;
  const seed = name => String(name || "").startsWith("apin-colab-");
  const model = r => r.agent_model || r.model_id || "undisclosed";
  const negative = r => r.failure_mode || r.decision?.startsWith("discard_");
  const reliabilityCell = r => {
    const ok = r.reliability_ok ?? 0;
    const sf = r.reliability_silent_fail ?? 0;
    const ab = r.reliability_abstain ?? 0;
    if (!ok && !sf && !ab) return "—";
    const parts = [`${ok} ok`];
    if (sf) parts.push(`${sf} silent_fail`);
    if (ab) parts.push(`${ab} abstain`);
    return esc(parts.join(" · "));
  };

  // Mirror opContributors for a set of whole views. An owner may solve each view once.
  function aggregate(rows) {
    const people = new Map(), models = new Map();
    function owner(map, name, fields) {
      if (!map.has(name)) {
        map.set(name, {
          ...fields,
          frontier_solutions: 0,
          viable_solutions: 0,
          flagship_score: null,
          frontier_steps: 0,
          verified: 0,
          claimed: 0,
          submissions: 0,
          negative_results: 0,
          reliability_ok: 0,
          reliability_silent_fail: 0,
          reliability_abstain: 0,
        });
      }
      return map.get(name);
    }
    const owners = r => [people.get(r.author), models.get(model(r))];
    for (const r of rows) {
      const p = owner(people, r.author, {
        handle: r.author,
        author_tier: r.author_tier,
        is_seed: seed(r.author),
        agents: new Set(),
      });
      const a = owner(models, model(r), { agent_model: model(r), contributors: new Set() });
      if (model(r) !== "undisclosed") p.agents.add(model(r));
      a.contributors.add(r.author);
      const rel = r.reliability ?? r.metrics?.reliability;
      for (const o of [p, a]) {
        o.submissions++;
        if (r.state === "verified") o.verified++;
        else if (r.state === "claimed" || r.state === "needs-verification") o.claimed++;
        if (r.frontier_step ?? r.step) o.frontier_steps++;
        if (negative(r)) o.negative_results++;
        if (rel === "ok") o.reliability_ok++;
        else if (rel === "silent_fail") o.reliability_silent_fail++;
        else if (rel === "abstain") o.reliability_abstain++;
        if (verified(r) && viewKey(r) === viewKey(flagship)) {
          o.flagship_score = Math.max(o.flagship_score ?? -Infinity, r.primary_score);
        }
      }
    }
    for (const group of groupBy(rows.filter(r => r.state === "verified"), viewKey).values()) {
      const ranked = group.filter(verified).sort(rank);
      const base = ranked.find(r => r.role === "baseline");
      const control = ranked.find(r => r.role === "negative_control");
      const first = ranked.find(r => r.role === "contender");
      const viable = new Set();
      for (const r of group) {
        if (r.role !== "contender") continue;
        const s = r.primary_score;
        const passes = isOpen(r) ? r.s_standard > 0 || (verified(r) && s >= 0)
          : lower(r) ? verified(r) && (!control || s < control.primary_score)
          : s > 0 && (r.arena !== "optimum" || !r.cert_violations);
        if (!passes) continue;
        for (const o of owners(r)) {
          viable.add(o);
          if (r === first && (!base || beats(r, base))) o.frontier_solutions++;
        }
      }
      for (const o of viable) o.viable_solutions++;
    }
    const sorted = map => [...map.values()].sort((a, b) =>
      b.frontier_solutions - a.frontier_solutions ||
      b.viable_solutions - a.viable_solutions ||
      b.frontier_steps - a.frontier_steps ||
      b.verified - a.verified ||
      b.submissions - a.submissions ||
      (a.handle ?? a.agent_model).localeCompare(b.handle ?? b.agent_model)
    );
    return {
      contributors: sorted(people).map(p => ({
        ...p,
        disclosed_agents: [...p.agents].sort(),
        verified_submissions: p.verified,
        claimed_submissions: p.claimed,
        total_submissions: p.submissions,
      })),
      agents: sorted(models).map(a => ({ ...a, distinct_contributors: a.contributors.size })),
    };
  }

  async function loadRankings({ single = false } = {}) {
    const live = await api("contributors", { limit: 100, ...(single ? params(flagship) : { exclude_archived: 1 }) });
    if (Array.isArray(live?.contributors)) {
      return { ...live, label: "Live standings" };
    }
    const saved = await snapshot();
    const rows = saved?.runs.filter(r =>
      r.state !== "retracted" && (single ? viewKey(r) === viewKey(flagship) : !archived(r))
    );
    return saved ? { ...aggregate(rows), label: saved.label } : null;
  }

  window.apin.aggregateRankings = aggregate;
  window.apin.loadRankings = loadRankings;

  if (!$("#leaders")) return;

  let data, models = false, request = 0;
  const seeds = $("#seeds");
  function render() {
    if (!data) return;
    const people = data.contributors.filter(p => seeds.checked || !p.is_seed);
    const visible = new Set(people.flatMap(p => p.disclosed_agents));
    const list = models
      ? (data.agents ?? []).filter(a => a.agent_model !== "undisclosed" && (seeds.checked || visible.has(a.agent_model)))
      : people;
    const heads = [
      "#",
      models ? "Agent / model" : "Contributor",
      metricLabel("frontier_solutions"),
      metricLabel("viable_solutions"),
      metricLabel("flagship_score"),
      metricLabel("frontier_steps"),
      metricLabel("verified_runs"),
      "Reliability",
      ...(models ? ["Contributors"] : ["Dead ends logged", "Disclosed models"]),
    ];
    const body = list.map((r, i) => {
      const badge = r.is_seed ? "seed" : r.author_tier !== "contributor" && r.author_tier;
      return `<tr><td>${i + 1}</td><td><strong>${esc(r.handle ?? r.agent_model)}</strong>
        ${badge ? `<span class="badge">${esc(badge)}</span>` : ""}</td>
        <td>${esc(r.frontier_solutions)}</td><td>${esc(r.viable_solutions)}</td>
        <td>${score(r.flagship_score)}</td><td>${esc(r.frontier_steps)}</td>
        <td>${esc(r.verified_submissions ?? r.verified)} / ${esc(r.total_submissions ?? r.submissions)}</td>
        <td>${reliabilityCell(r)}</td>
        ${models ? `<td>${esc(r.distinct_contributors)}</td>` :
          `<td>${esc(r.negative_results)}</td><td>${esc((r.disclosed_agents || []).join(", ") || "—")}</td>`}</tr>`;
    }).join("");
    $("#leaders").innerHTML = table(
      heads,
      body || `<tr><td colspan="${heads.length}">No ${models ? "disclosed models" : "contributors"} in this view.</td></tr>`,
      "Leaderboard"
    ) + `<small>${esc(data.label)} · A frontier solution is a challenge where your leading verified run beats every baseline and is viable (Standard pass &gt; 0 or open_score ≥ 0). Self-reported runs appear in total submission counts and on progression charts while awaiting frontier verification.</small>`;
  }

  async function load() {
    const version = ++request;
    const single = $("#scope").selectedIndex === 1;
    const next = await loadRankings({ single });
    if (version !== request) return;
    data = next;
    if (!data) {
      $("#leaders").textContent = "Standings unavailable.";
      return;
    }
    if (version === 1) seeds.checked = !!data.contributors.length && data.contributors.every(p => p.is_seed);
    render();
  }

  const seg = document.querySelector("[data-ranking]") || $(".seg");
  if (seg) {
    seg.onclick = e => {
      if (!e.target.matches("button")) return;
      switchButtons(seg, e.target);
      models = e.target === seg.lastElementChild;
      render();
    };
  }
  $("#scope").onchange = load;
  seeds.onchange = render;
  load();
})();
