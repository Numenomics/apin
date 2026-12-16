(async function () {
  "use strict";
  const {
    $, flagship, esc, viewKey, params, isOpen, archived, verified,
    metric, formatPrimary, describeView, viewCategory, family,
    rank, groupBy, api, boardIndex, table, switchButtons, board,
  } = window.apin;

  const [index, featured] = await Promise.all([boardIndex(), api("featured")]);
  const { views, live } = index;
  const catalog = [...views.values()].sort((a, b) =>
    viewCategory(a) - viewCategory(b) ||
    Number(b.suite === "frontier") - Number(a.suite === "frontier") ||
    family(a).localeCompare(family(b)) ||
    a.suite.localeCompare(b.suite) ||
    a.hardware_profile.localeCompare(b.hardware_profile)
  );
  const categories = $("#categories");
  const paired = $("#paired");
  const lane = $("#lane");
  const picker = $("#switch-board");
  let selected, filter = 0;

  for (const profile of [...new Set(catalog.map(v => v.hardware_profile))].sort()) {
    lane.add(new Option(profile, profile));
  }
  for (const [label, group] of groupBy(catalog, family)) {
    const options = document.createElement("optgroup");
    options.label = label;
    for (const v of group) {
      options.append(new Option(`${describeView(v)[0]} · ${v.hardware_profile}`, viewKey(v)));
    }
    picker.append(options);
  }
  picker.onchange = () => {
    location.hash = new URLSearchParams(params(views.get(picker.value)));
  };

  function catalogRow(v) {
    const key = viewKey(v);
    const [name, dim] = describeView(v);
    const rows = index.rows(v).filter(verified).sort(rank);
    const feat = isOpen(v) && v.hardware_profile === "cpu-1" && featured?.boards?.find(b => b.suite === v.suite);
    const base = feat?.baseline ?? rows.find(r => r.role === "baseline");
    const contender = feat?.leader ?? rows.find(r => r.role === "contender");
    const count = live.get(key)?.verified_submissions ?? (feat?.verified_count || rows.length);
    const value = r => r ? `<span title="${esc(r.method)}">${formatPrimary(v, r.primary_score)}</span>` : "—";
    return `<tr data-key="${esc(key)}" ${v === selected ? 'aria-current="true"' : ""}>
      <td><a href="#${new URLSearchParams(params(v))}">${esc(name)}</a><small>${esc(family(v))} · ${esc(dim)}</small></td>
      <td>${esc(v.hardware_profile)}</td><td>${esc(metric(v))}</td>
      <td>${value(base)}</td><td>${value(contender)}</td><td>${Number(count)}</td></tr>`;
  }

  function renderCatalog() {
    $("#archive").hidden = !paired.checked;
    const available = catalog.filter(v => archived(v) === paired.checked && (!filter || viewCategory(v) === filter));
    for (const option of lane.options) {
      option.disabled = !!option.value && !available.some(v => v.hardware_profile === option.value);
    }
    if (lane.selectedOptions[0]?.disabled) lane.value = "";
    const visible = available.filter(v => !lane.value || v.hardware_profile === lane.value);
    $("#board-count").textContent = `${visible.length} ${visible.length === 1 ? "board" : "boards"}`;
    $("#catalog").innerHTML = visible.length ? table(
      ["Challenge", "Profile", "Metric", "Best baseline", "Best contender", "Verified runs"],
      visible.map(catalogRow).join(""),
      "Challenge catalog"
    ) + `<small>${esc(index.label)}</small>` : "<p>No boards match this filter.</p>";
  }

  function changeFilter(category) {
    filter = category;
    switchButtons(categories, categories.children[category]);
    renderCatalog();
  }
  categories.onclick = e => {
    if (!e.target.matches("button")) return;
    paired.checked = false;
    changeFilter([...categories.children].indexOf(e.target));
  };
  paired.onchange = () => changeFilter(paired.checked ? 1 : 0);
  lane.onchange = renderCatalog;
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
      return `<div><h3>${title}</h3>${body ? `<ul>${body}</ul>` : "<p>None.</p>"}</div>`;
    }
    $("#log").innerHTML = [attempts, failures, claims, notes].every(Boolean) ? "" : "<p>Some log entries failed to load.</p>";
    $("#log").insertAdjacentHTML("beforeend", `<div class="logs">${section("Dead ends",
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

  async function select() {
    if (selected && ["#categories", "#detail"].includes(location.hash)) return;
    const hash = new URLSearchParams(location.hash.slice(1));
    const search = new URLSearchParams(location.search);
    const get = k => hash.get(k) || search.get(k);
    const profile = get("profile") || get("hardware_profile");
    const candidates = catalog.filter(v =>
      (!get("arena") || v.arena === get("arena")) &&
      (!get("suite") || v.suite === get("suite"))
    );
    // Older links may name a lane without a study. Resolve only unambiguous aliases.
    const match = candidates.find(v => !profile || v.hardware_profile === profile);
    const alias = !match && get("suite") && candidates.length === 1 ? candidates[0] : null;
    selected = match ?? alias ?? views.get(viewKey(flagship)) ?? flagship;
    paired.checked = archived(selected);
    if (lane.value !== selected.hardware_profile) lane.value = "";
    changeFilter(paired.checked ? 1 : viewCategory(selected) === filter ? filter : 0);
    picker.value = viewKey(selected);
    const [name, , description] = describeView(selected);
    $("#jump").textContent = `${name} · ${selected.hardware_profile} ↓`;
    $("#challenge").textContent = `${name} · ${selected.hardware_profile}`;
    $("#profile-note").hidden = !alias;
    $("#profile-note").textContent = alias ? `No results on ${profile}; showing ${selected.hardware_profile}.` : "";
    $("#description").textContent = description;
    $("#cli").innerHTML = commands(selected);
    const view = selected;
    log(view);
    await Promise.all([board(view, get("sub"), { mode: "challenge", root: $("#board") }), document.fonts.ready]);
    if (selected !== view) return;
    if (location.hash === "#detail" || ((get("suite") || get("arena")) && location.hash !== "#categories")) jumpToDetail();
  }
  window.addEventListener("hashchange", select);
  select();
})();
