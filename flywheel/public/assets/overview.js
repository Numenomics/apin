/* Welcoming Overview page: Flagship Frontier Progression, Participant Leaderboard & Records by Challenge. */
(async function () {
  "use strict";
  const {
    $, BOARDS, flagship, esc, score, percent, viewKey, params, isOpen, archived, verified,
    metricLabel, primaryMetric, metric, formatPrimary, describeView, viewCategory,
    beats, rank, groupBy, api, snapshot, table, switchButtons,
    board, progression, miniChart, loadRankings,
  } = window.apin;

  const FEATURED_POSTERIOR_SUITES = new Set([
    "frontier_funnel_10d",
    "frontier_student_t_mix_10d",
    "frontier_ill_cond_100d",
    "frontier_ordinal_17d",
    "frontier_gp_funnel_27d",
    "frontier_bnn_moons_28d",
  ]);

  // 1. Kick off Flagship Frontier Progression immediately (no Standings dump on Overview).
  board(flagship, null, { mode: "overview", root: $("#board") });

  // 2. Compact Participant Leaderboard (Contributors | Models).
  const participantsRoot = $("#participants");
  const rankingSeg = document.querySelector("[data-ranking]");
  let rankData = null;
  let showModels = false;

  function renderParticipants() {
    if (!participantsRoot) return;
    if (!rankData) {
      participantsRoot.textContent = "Standings unavailable.";
      return;
    }
    const nonSeedPeople = (rankData.contributors || []).filter(p => !p.is_seed);
    const showingSeedsFallback = nonSeedPeople.length === 0;
    const people = showingSeedsFallback ? (rankData.contributors || []) : nonSeedPeople;
    const visibleModels = new Set(people.flatMap(p => p.disclosed_agents || []));
    const modelsList = (rankData.agents || []).filter(a =>
      a.agent_model && a.agent_model !== "undisclosed" &&
      (showingSeedsFallback || visibleModels.has(a.agent_model) || a.submissions > 0)
    );
    const list = (showModels ? modelsList : people).slice(0, 8);
    const heads = ["#", showModels ? "Model" : "Contributor", metricLabel("leads"), metricLabel("steps_short")];

    const body = list.map((r, idx) => {
      const name = r.handle ?? r.agent_model;
      const total = r.total_submissions ?? r.submissions ?? 0;
      const ver = r.verified_submissions ?? r.verified ?? 0;
      const claimed = r.claimed_submissions ?? r.claimed ?? Math.max(0, total - ver);
      const subParts = [];
      if (Number.isFinite(r.flagship_score)) subParts.push(`Flagship ${score(r.flagship_score)}`);
      if (ver > 0) subParts.push(`${ver} verified`);
      if (claimed > 0) subParts.push(`${claimed} self-reported`);
      if (!showModels && Array.isArray(r.disclosed_agents) && r.disclosed_agents.length) {
        subParts.push(r.disclosed_agents[0]);
      } else if (showModels && r.distinct_contributors) {
        subParts.push(`${r.distinct_contributors} contributor${r.distinct_contributors === 1 ? "" : "s"}`);
      }
      const subline = subParts.length ? `<small>${esc(subParts.join(" · "))}</small>` : "";
      const seedBadge = r.is_seed ? ' <span class="badge">seed</span>' : "";
      return `<tr>
        <td>${idx + 1}</td>
        <td><strong>${esc(name)}</strong>${seedBadge}${subline}</td>
        <td>${esc(r.frontier_solutions ?? 0)}</td>
        <td>${esc(r.frontier_steps ?? 0)}</td>
      </tr>`;
    }).join("");

    const note = showingSeedsFallback
      ? "Showing baseline seed accounts until external runs are verified."
      : "Ranked by verified challenge leads and frontier record steps (seed accounts hidden).";
    participantsRoot.innerHTML = table(
      heads,
      body || `<tr><td colspan="4">No ${showModels ? "disclosed models" : "contributors"} recorded yet.</td></tr>`,
      "Participant leaderboard"
    ) + `<small>${esc(note)}</small>`;
  }

  if (rankingSeg) {
    rankingSeg.onclick = e => {
      if (!e.target.matches("button")) return;
      switchButtons(rankingSeg, e.target);
      showModels = e.target.dataset.mode === "models";
      renderParticipants();
    };
  }

  loadRankings({ single: false }).then(res => {
    rankData = res;
    renderParticipants();
  });

  // 3. Records by Challenge (miniature progression step-charts across active challenges).
  const recordsGrid = $("#records-grid");
  const recordCats = $("#record-cats");
  const expandBtn = $("#records-expand");
  if (!recordsGrid) return;

  const [overview, saved] = await Promise.all([
    api("overview", { provenance: "all" }),
    snapshot(),
  ]);
  const liveViews = Array.isArray(overview?.views) ? overview.views : null;
  const snapGroups = groupBy(saved?.runs ?? [], viewKey);

  const viewsMap = new Map();
  const suitesWithRuns = new Set();
  function registerView(row) {
    const { arena, hardware_profile, suite } = row;
    if (archived(row) || (arena === "posterior" && hardware_profile === "cpu-1" && suite === "frontier")) return;
    viewsMap.set(viewKey(row), { arena, hardware_profile, suite });
    suitesWithRuns.add(`${arena}:${suite}`);
  }
  for (const row of liveViews ?? saved?.runs ?? []) registerView(row);
  for (const b of BOARDS) {
    if (!b.is_generalist && !suitesWithRuns.has(`posterior:${b.suite}`)) {
      registerView({ ...flagship, suite: b.suite });
    }
  }

  const allViews = [...viewsMap.values()].sort((a, b) => viewCategory(a) - viewCategory(b));
  let activeCategory = 1;
  let showAllPosterior = false;
  const rowsCache = new Map();

  function initialRowsFor(v) {
    const k = viewKey(v);
    if (rowsCache.has(k)) return rowsCache.get(k);
    const snapRows = snapGroups.get(k) ?? [];
    const live = liveViews?.find(x => viewKey(x) === k);
    if (!live?.top?.length) return snapRows;
    const byId = new Map(snapRows.map(r => [r.id, r]));
    for (const r of live.top) byId.set(r.id, { ...byId.get(r.id), ...r });
    return [...byId.values()];
  }

  function cardSummary(v, rows) {
    const clean = rows.filter(r => r && r.role !== "negative_control" && r.state !== "retracted" && r.state !== "disputed");
    const ver = clean.filter(verified).sort(rank);
    const base = ver.find(r => r.role === "baseline") ?? null;
    const cont = ver.find(r => r.role === "contender") ?? null;
    const leader = cont && (!base || beats(cont, base, v)) ? cont : null;
    const holder = leader ?? base ?? ver[0] ?? null;
    const pm = primaryMetric(v);
    const claimedTop = clean
      .filter(r => !verified(r) && Number.isFinite(r.claimed_primary_score))
      .sort((a, b) => (pm.dir === "down" ? 1 : -1) * (a.claimed_primary_score - b.claimed_primary_score))[0] ?? null;
    return { leader, base, holder, claimedTop, pm };
  }

  // Bounded-concurrency lazy hydration of full progression series for visible mini-charts.
  const hydrateQueue = [];
  let activeHydrations = 0;
  const hydratedKeys = new Set();

  function pumpHydration() {
    while (activeHydrations < 3 && hydrateQueue.length > 0) {
      const item = hydrateQueue.shift();
      const key = viewKey(item.view);
      if (hydratedKeys.has(key)) continue;
      hydratedKeys.add(key);
      activeHydrations += 1;
      progression(item.view).then(pts => {
        if (Array.isArray(pts) && pts.length) {
          rowsCache.set(key, pts);
          const card = recordsGrid.querySelector(`[data-view="${CSS.escape(key)}"]`);
          if (card) updateMiniCard(card, item.view, pts);
        }
      }).finally(() => {
        activeHydrations -= 1;
        pumpHydration();
      });
    }
  }

  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver(entries => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          io.unobserve(entry.target);
          const key = entry.target.dataset.view;
          const v = viewsMap.get(key);
          if (v && !hydratedKeys.has(key)) {
            hydrateQueue.push({ view: v });
            pumpHydration();
          }
        }
      }, { rootMargin: "160px" })
    : null;

  function renderCardInner(v, rows) {
    const [name, dim] = describeView(v);
    const { leader, holder, claimedTop, pm } = cardSummary(v, rows);
    const fmt = val => formatPrimary(v, val);
    const device = holder?.metrics?.hardware_device;
    const hwTag = device ? `${v.hardware_profile} (${device})` : v.hardware_profile;
    let leadLine = "No verified runs yet";
    let subMeta = esc(`${pm.label} · ${hwTag}`);
    if (holder) {
      leadLine = `<strong>${fmt(holder.primary_score)}</strong> <span class="mini-method">${esc(holder.method)}</span>`;
      subMeta = esc(`${leader ? holder.author : "Best baseline"} · ${pm.label}`);
    }
    const claimNote = claimedTop && (!holder || beats(claimedTop, holder, v))
      ? `<span class="mini-claim">Self-reported ${fmt(claimedTop.claimed_primary_score)} awaiting verification</span>`
      : "";
    return `<div class="mini-head">
        <h3>${esc(name)}</h3>
        <span class="mini-dim">${esc(dim)} · ${esc(v.hardware_profile)}</span>
      </div>
      <div class="mini-lead">${leadLine}</div>
      <small class="mini-meta">${subMeta}</small>
      ${claimNote}
      <div class="mini-plot">${miniChart(v, rows)}</div>`;
  }

  function updateMiniCard(cardEl, v, rows) {
    cardEl.innerHTML = renderCardInner(v, rows);
  }

  function renderRecords() {
    const inCat = allViews.filter(v => viewCategory(v) === activeCategory);
    let shown = inCat;
    if (activeCategory === 1 && !showAllPosterior) {
      const bySuite = new Map();
      for (const v of inCat) {
        if (!FEATURED_POSTERIOR_SUITES.has(v.suite)) continue;
        const prev = bySuite.get(v.suite);
        if (!prev || (prev.hardware_profile !== "cpu-1" && v.hardware_profile === "cpu-1")) {
          bySuite.set(v.suite, v);
        }
      }
      shown = [...bySuite.values()];
    }

    recordsGrid.innerHTML = shown.map(v => {
      const key = viewKey(v);
      const href = `/challenges/#${new URLSearchParams(params(v))}`;
      return `<a class="record-mini" href="${href}" data-view="${esc(key)}">${renderCardInner(v, initialRowsFor(v))}</a>`;
    }).join("") || "<p>No challenges in this category.</p>";

    if (expandBtn) {
      if (activeCategory === 1 && inCat.length > FEATURED_POSTERIOR_SUITES.size) {
        expandBtn.hidden = false;
        expandBtn.textContent = showAllPosterior
          ? "Show 6 signature bottleneck targets"
          : `Show all ${inCat.length} posterior views`;
      } else {
        expandBtn.hidden = true;
      }
    }

    if (io) {
      for (const card of recordsGrid.querySelectorAll(".record-mini")) io.observe(card);
    }
  }

  if (recordCats) {
    recordCats.onclick = e => {
      const btn = e.target.closest("button[data-cat]");
      if (!btn) return;
      activeCategory = Number(btn.dataset.cat) || 1;
      switchButtons(recordCats, btn);
      renderRecords();
    };
  }

  if (expandBtn) {
    expandBtn.onclick = () => {
      showAllPosterior = !showAllPosterior;
      renderRecords();
    };
  }

  renderRecords();
})();
