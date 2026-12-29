/* Challenges: one row per target, or one board when the URL names it. */
(async function () {
  "use strict";
  const {
    $, BOARDS, flagship, esc, viewKey, params, isOpen, archived, verified, isSeed, access,
    formatPrimary, methodLabel, describeView, family,
    rank, groupBy, api, boardIndex, table, board, mainRuns, targetRuns, partition,
  } = window.apin;

  const [index, runs] = await Promise.all([boardIndex(), mainRuns()]);
  // Main challenge runs score every public target on one core, including targets without a one-core reference.
  for (const { suite } of BOARDS) {
    const view = { ...flagship, suite };
    if (!index.views.has(viewKey(view)) && targetRuns(suite, runs).length) index.views.set(viewKey(view), view);
  }
  const views = [...index.views.values()];
  const laneName = { "cpu-1": "One core", "cpu-N": "Multicore", "gpu-T4": "GPU" };
  const lanes = ["cpu-1", "cpu-N", "gpu-T4"];
  const href = v => "#" + new URLSearchParams(params(v));
  let selected = null;

  function bestReference(view) {
    return index.rows(view).filter(r => isSeed(r) && verified(r)).sort(rank)[0];
  }
  function bestRun(view) {
    const own = index.rows(view).filter(r => !isSeed(r));
    return partition(view.suite === "frontier" && view.hardware_profile === "cpu-1" ? runs ?? own : [...own,
      ...(view.hardware_profile === "cpu-1" ? targetRuns(view.suite, runs) : [])]).best;
  }
  const cell = (view, r, by) => !r ? '<td class="none">—</td>'
    : `<td><b>${formatPrimary(view, r.primary_score)}</b><small>${by ? esc(r.author) : access(r) + esc(methodLabel(r.method).replace(/ \((white|black)-box\)/, ""))}</small></td>`;

  function renderCatalog() {
    const best = bestRun(flagship);
    $("#main-board").innerHTML = `<span><strong>Main challenge</strong>19 public and 8 sealed targets, one core</span>
      ${best ? `<span class="feature-score"><b>${formatPrimary(flagship, best.primary_score)}</b>${esc(best.author)}</span>` : ""}`;
    const groups = groupBy(BOARDS.filter(b => !b.is_generalist), b => family({ ...flagship, suite: b.suite }));
    const names = { Structural: "Known shapes", "Applied & BNN": "Applied and BNN", posteriordb: "posteriordb" };
    const rows = [...groups].map(([name, list]) => `<tr class="group"><th colspan="4" scope="colgroup">${esc(names[name] ?? name)}</th></tr>` +
      list.map(({ suite }) => {
        const one = { ...flagship, suite }, many = { ...one, hardware_profile: "cpu-N" };
        const [title, dim] = describeView(one);
        const open = index.views.has(viewKey(one)) ? one : many;
        return `<tr data-href="${esc(href(open))}"><td><a href="${esc(href(open))}">${esc(title)}</a><small>${esc(dim)}</small></td>
          ${cell(one, bestRun(one), true)}${cell(one, bestReference(one))}${cell(many, bestReference(many))}</tr>`;
      }).join("")).join("");
    const others = views.filter(v => !archived(v) && (v.arena !== "posterior" || ((v.suite === "frontier" || v.suite === "frontier_v08") && v.hardware_profile !== "cpu-1")));
    const studies = views.filter(archived);
    const list = items => `<ul class="board-list">${items.map(v => {
      const [title, dim] = describeView(v), top = bestReference(v);
      return `<li><a href="${esc(href(v))}">${esc(title)}</a><small>${esc(dim)}</small>
        ${top ? `<span><b>${formatPrimary(v, top.primary_score)}</b> ${esc(methodLabel(top.method))}</span>` : ""}</li>`;
    }).join("")}</ul>`;
    $("#catalog").innerHTML = table(["Target", "Best contributor, one core", "Best reference, one core", "Best reference, multicore"], rows, "Targets") +
      `<p class="note"><span class="access"></span> Black-box (log density and gradient only) <span class="access white"></span> White-box (reads the model code). Open Score, higher is better. Contributors get 100,000 evaluations per target. Reference runs have no evaluation cap.</p>
      <h2>Other arenas</h2><p>Cascade: Open Score, higher is better. Prism and Epistemic PFN: Energy Score, lower is better.</p>${list(others)}
      ${studies.length ? `<details class="studies"><summary>Paired release studies (${studies.length})</summary>${list(studies)}</details>` : ""}`;
  }
  $("#catalog").onclick = e => {
    const row = e.target.closest("tr[data-href]");
    if (row && !e.target.closest("a") && !getSelection().toString()) location.hash = row.dataset.href;
  };

  function commands(v) {
    const { arena, hardware_profile, suite } = v;
    const lines = isOpen(v) && hardware_profile === "cpu-1" ? [
      `uv run apin bench my_sampler.py --board ${suite}`,
      `uv run apin submit my_sampler.py --board ${suite} --name my_sampler --agent <harness> --model <exact_model> --summary "Describe the complete method"`,
    ] : [`uv run apin leaderboard --arena ${arena} --profile ${hardware_profile} --suite ${suite}`];
    return lines.map((cmd, i) => `<div class="command"><code id="cmd${i}">${esc(cmd)}</code><button data-copy="cmd${i}">Copy</button></div>`).join("") +
      (!archived(v) && !isOpen(v) ? '<a href="/docs/#http">Submit through the HTTP API</a>' : "");
  }

  async function log(v) {
    $("#log").textContent = "Loading log…";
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
        <small>${esc(r.author || r.agent)}, ${esc(r.created_at?.slice(0, 10))}</small>
        ${esc(r.breaks_at || r.reason || r.body || r.failure_mode || r.state_reason)}
        ${r.salvage ? `<p>Reusable: ${esc(r.salvage)}</p>` : ""}</li>`).join("");
      return `<div><h3>${title}</h3>${body ? `<ul>${body}</ul>` : "<p>None.</p>"}</div>`;
    }
    $("#log").innerHTML = [attempts, failures, claims, notes].every(Boolean) ? "" : "<p>Some log entries failed to load.</p>";
    $("#log").insertAdjacentHTML("beforeend", `<div class="logs">${section("Dead ends",
      [...dead, ...failures?.entries ?? [], ...failures?.refuted_hypotheses ?? []])}
      ${section("Active attempts", [...active, ...claims?.claims ?? []])}
      ${section("Notes", notes?.notes ?? [])}</div>`);
  }

  function route() {
    const hash = new URLSearchParams(location.hash.slice(1)), search = new URLSearchParams(location.search);
    const get = k => hash.get(k) || search.get(k);
    const [arena, suite, profile] = [get("arena"), get("suite"), get("profile") || get("hardware_profile")];
    if (!arena && !suite) return null;
    const matches = views.filter(v => (!arena || v.arena === arena) && (!suite || v.suite === suite));
    const exact = matches.find(v => !profile || v.hardware_profile === profile);
    // Older links may name a profile without results. Follow them only when one board fits.
    const view = exact ?? (suite && matches.length === 1 ? matches[0] : flagship);
    return { view, sub: get("sub"), missing: exact ? null : profile };
  }

  async function show() {
    const target = route();
    $("#catalog-view").hidden = Boolean(target);
    $("#board-view").hidden = !target;
    if (!target) {
      selected = null;
      document.title = "Challenges | apin";
      renderCatalog();
      return;
    }
    const { view, sub, missing } = target;
    selected = view;
    const [title, , description] = describeView(view);
    const name = view.suite === "frontier" && view.hardware_profile === "cpu-1" ? "Main challenge" : title;
    document.title = `${name} | apin`;
    $("#challenge").textContent = name;
    $("#description").textContent = description;
    const siblings = lanes.map(p => views.find(v => v.arena === view.arena && v.suite === view.suite && v.hardware_profile === p)).filter(Boolean);
    $("#lanes").innerHTML = siblings.length > 1 ? siblings.map(v =>
      `<a href="${esc(href(v))}"${v === view ? ' aria-current="true"' : ""}>${laneName[v.hardware_profile]}</a>`).join("") : "";
    $("#profile-note").hidden = !missing;
    $("#profile-note").textContent = missing ? `No results on ${missing}. Showing ${view.hardware_profile}.` : "";
    $("#submit").hidden = archived(view);
    $("#submit h2").textContent = isOpen(view) && view.hardware_profile === "cpu-1" ? "Submit a run" : "Read via CLI";
    $("#cli").innerHTML = commands(view);
    log(view);
    scrollTo(0, 0);
    $("#challenge").focus({ preventScroll: true });
    await board(view, sub, $("#board"));
  }
  $("#back").onclick = e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    history.pushState(null, "", "/challenges/");
    show();
    scrollTo(0, 0);
  };
  addEventListener("hashchange", show);
  addEventListener("popstate", () => { if (!location.hash) show(); });
  show();
})();
