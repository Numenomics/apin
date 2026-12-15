(async function () {
  "use strict";
  const {
    $, BOARDS, flagship, esc, percent, viewKey, params, isOpen, archived, verified,
    metricLabel, primaryMetric, metric, formatPrimary, describeView, viewCategory,
    beats, rank, groupBy, api, snapshot, table, switchButtons, board,
  } = window.apin;

  const [overview, featured] = await Promise.all([api("overview"), api("featured")]);
  const liveViews = Array.isArray(overview?.views) ? overview.views : null;
  const saved = liveViews === null ? await snapshot() : null;
  const groups = groupBy(saved?.runs ?? [], viewKey);
  const views = new Map();
  function add(row) {
    const { arena, hardware_profile, suite } = row;
    views.set(viewKey(row), { arena, hardware_profile, suite });
  }
  add(flagship);
  for (const { suite } of BOARDS) add({ ...flagship, suite });
  for (const row of liveViews ?? saved?.runs ?? []) add(row);
  const catalog = Array.from(views.values()).sort((a, b) => viewCategory(a) - viewCategory(b));
  let selected, filter = 0;

  function summary(v) {
    const live = liveViews?.find(x => viewKey(x) === viewKey(v));
    const feat = isOpen(v) && v.hardware_profile === "cpu-1" && featured?.boards?.find(b => b.suite === v.suite);
    const rows = (live?.top ?? groups.get(viewKey(v)) ?? []).filter(verified).sort(rank);
    const base = feat ? feat.baseline : rows.find(r => r.role === "baseline");
    const contender = feat ? feat.leader : rows.find(r => r.role === "contender");
    const record = contender && (!base || beats(contender, base, v)) ? contender : null;
    const count = feat?.verified_count ?? live?.verified_submissions ?? (liveViews || saved ? rows.length : null);
    return [base, record, count];
  }

  function renderCatalog() {
    const paired = $("#paired").checked;
    $("#archive").hidden = !paired;
    const visible = catalog.filter(v => archived(v) === paired && (paired || !filter || viewCategory(v) === filter));
    const body = visible.map(v => {
      const [name, dim] = describeView(v);
      const [base, record, count] = summary(v);
      const pm = primaryMetric(v);
      const value = r => {
        if (!r) return "—";
        const main = formatPrimary(v, r.primary_score);
        const prec = pm.key === "s_standard" && Number.isFinite(r.s_precision)
          ? `<small>Precision ↑ ${percent(r.s_precision)}</small>`
          : "";
        return `<span title="${esc(r.method)}">${main}</span>${prec}`;
      };
      const device = (record ?? base)?.metrics?.hardware_device;
      const trackLabel = device ? `${v.arena} / ${v.hardware_profile} (${device})` : `${v.arena} / ${v.hardware_profile}`;
      return `<tr data-key="${esc(viewKey(v))}" ${viewKey(v) === viewKey(selected) ? 'aria-current="true"' : ""}>
        <td><a href="#${new URLSearchParams(params(v))}">${esc(name)}</a></td>
        <td>${esc(trackLabel)}</td><td>${esc(dim)}</td><td>${esc(metric(v))}</td>
        <td>${value(base)}</td><td>${value(record)}</td><td>${count === null ? "—" : Number(count)}</td></tr>`;
    }).join("");
    $("#catalog").innerHTML = table(
      ["Challenge", "Track & hardware", "Targets / dim", "Primary metric", "Best baseline", "Leading contender", metricLabel("verified_runs")],
      body,
      "Challenge catalog"
    ) + (saved ? `<small>${esc(saved.label)}</small>` : "");
  }

  function changeFilter(index) {
    filter = index;
    switchButtons($("#categories"), $("#categories").children[index]);
    renderCatalog();
  }
  $("#categories").onclick = e => {
    if (!e.target.matches("button")) return;
    $("#paired").checked = false;
    changeFilter([...$("#categories").children].indexOf(e.target));
  };
  $("#paired").onchange = () => changeFilter(0);
  $("#catalog").onclick = event => {
    const row = event.target.closest("tr[data-key]");
    if (!row || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const hash = "#" + new URLSearchParams(params(views.get(row.dataset.key)));
    if (location.hash === hash) jumpToDetail();
    else location.hash = hash;
  };

  function commands(v) {
    const { arena, hardware_profile, suite } = v;
    const lines = isOpen(v) && hardware_profile === "cpu-1" ? [
      `uv run apin bench my_sampler.py --board ${suite}`,
      `uv run apin submit my_sampler.py --board ${suite} --name my_sampler --agent <harness> --model <exact_model> --summary "Describe the complete method"`,
    ] : [`uv run apin leaderboard --arena ${arena} --profile ${hardware_profile} --suite ${suite}`];
    if (lines.length === 1 && !archived(v)) {
      if (["evidence", "audit", "sbi", "amortized"].includes(arena)) lines.unshift(`uv run apin arenas --arena ${arena}`);
      if (["optimum", "pde"].includes(arena)) lines.unshift(`uv run apin ${arena}`);
    }
    return lines.map((cmd, i) => `<div class="command"><code id="cmd${i}">${esc(cmd)}</code><button data-copy="cmd${i}">Copy</button></div>`).join("") +
      (!archived(v) && !isOpen(v) ? '<a href="/docs/#http">Submit via POST /api/submissions</a>' : "");
  }

  async function log(v) {
    $("#log").textContent = "Loading research log…";
    const query = params(v);
    const [attempts, failures, claims, notes] = await Promise.all([
      api("attempts", { arena: v.arena, limit: 200 }),
      api("negative-memory", query),
      api("claims", query),
      api("notes", query),
    ]);
    if (v !== selected) return;
    const recent = attempts?.attempts?.filter(a => !a.suite || a.suite === v.suite) ?? [];
    const dead = recent.filter(a => a.outcome === "dead_end");
    const active = recent.filter(a => a.outcome === "working");
    function section(title, rows) {
      const body = rows.map(r => `<li><strong>${esc(r.strategy || r.title || r.method || r.summary || r.task_id)}</strong>
        <small>${esc(r.author || r.agent)} · ${esc(r.created_at?.slice(0, 10))}</small>
        ${esc(r.breaks_at || r.reason || r.body || r.failure_mode || r.state_reason)}
        ${r.salvage ? `<p>Reusable findings · ${esc(r.salvage)}</p>` : ""}</li>`).join("");
      return `<div><h3>${title}</h3>${body ? `<ul>${body}</ul>` : "<p>None reported.</p>"}</div>`;
    }
    $("#log").innerHTML = [attempts, failures, claims, notes].every(Boolean) ? "" : "<p>Some research logs are unavailable.</p>";
    $("#log").insertAdjacentHTML("beforeend", `<div class="logs">${section("Failures / dead ends",
      [...dead, ...failures?.entries ?? [], ...failures?.refuted_hypotheses ?? []])}
      ${section("Active attempts", [...active, ...claims?.claims ?? []])}
      ${section("Notes", notes?.notes ?? [])}</div>`);
  }

  function jumpToDetail() {
    $("#challenge").focus({ preventScroll: true });
    $("#detail").scrollIntoView();
  }
  $("#jump").onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    jumpToDetail();
  };

  function select() {
    if (selected && ["#categories", "#detail"].includes(location.hash)) return;
    const hash = new URLSearchParams(location.hash.slice(1));
    const search = new URLSearchParams(location.search);
    const get = k => hash.get(k) || search.get(k);
    const profile = get("profile") || get("hardware_profile");
    const match = catalog.find(v =>
      (!get("arena") || v.arena === get("arena")) &&
      (!profile || v.hardware_profile === profile) &&
      (!get("suite") || v.suite === get("suite"))
    );
    selected = match ?? flagship;
    $("#paired").checked = archived(selected);
    changeFilter(viewCategory(selected) === filter ? filter : 0);
    const [name, , description] = describeView(selected);
    $("#jump").textContent = `Selected: ${name} ↓`;
    $("#challenge").textContent = name;
    $("#description").textContent = description;
    $("#cli").innerHTML = commands(selected);
    board(selected, get("sub"), { mode: "challenge", root: $("#board") });
    log(selected);
    if (location.hash === "#detail" || ((get("suite") || get("arena")) && location.hash !== "#categories")) jumpToDetail();
  }
  window.addEventListener("hashchange", select);
  select();
})();
