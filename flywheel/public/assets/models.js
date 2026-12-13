/* apin Models page: Offline development campaigns.
   Displays Model x Harness x Codex(off/on), eligibility badge, direction-aware held-out native metric,
   Public -> Held-Out gap, AUARC, tokens/cost, wall time, stop reason, and full campaign detail drawer. */
(function () {
  "use strict";

  const { $, esc, fmt, isNum, status, cmd, api, drawer } = apin;

  apin.mount("models");

  const state = {
    trackKey: "all",
    codexMode: "all",
    protocolId: "all",
    allProtocols: [],
    releases: new Set(),
    tracks: [],
    runs: [],
    liveAvailable: false,
    snapshotNote: "",
    seq: 0,
  };

  const ELIGIBILITY_META = {
    eligible: { tone: "good", label: "eligible" },
    disqualified: { tone: "bad", label: "disqualified" },
    infra_miss: { tone: "warn", label: "infra error" },
  };

  const STOP_LABELS = {
    self_declared: "self-declared",
    wall_cap: "wall cap",
    token_cap: "token cap",
    eval_cap: "eval cap",
    error: "error",
  };

  function dirArrow(dir) {
    return dir === "lower_is_better" ? "↓" : "↑";
  }

  function formatMetric(val, dir, name) {
    if (!isNum(val)) return "—";
    const digits = dir === "lower_is_better" || String(name || "").toLowerCase().includes("energy") ? 4 : 3;
    return fmt.score(val, digits);
  }

  function formatPublicVsHeldout(r) {
    const dir = r.metric_direction || "higher_is_better";
    const pubVal = r.public_metric_value;
    const heldVal = r.heldout_metric_value;
    if (!isNum(pubVal) && !isNum(heldVal)) return '<span class="sub">—</span>';

    const pubName = r.public_metric_name || r.final_public?.native_metric_name || null;
    const heldName = r.final_heldout?.native_metric_name || r.native_metric_name || null;
    const pubDir = r.final_public?.metric_direction || dir;
    const heldDir = r.final_heldout?.metric_direction || dir;
    const pubStr = isNum(pubVal) ? formatMetric(pubVal, pubDir, pubName) : "—";
    const heldStr = isNum(heldVal) ? formatMetric(heldVal, heldDir, heldName) : "—";

    const pubElig = r.public_eligibility ?? r.final_public?.eligibility ?? null;
    const bothEligible = r.eligibility === "eligible" && pubElig === "eligible";
    const sameMetric =
      bothEligible &&
      isNum(pubVal) &&
      isNum(heldVal) &&
      Boolean(pubName) &&
      Boolean(heldName) &&
      pubName === heldName &&
      pubDir === heldDir;

    if (sameMetric) {
      const diff = Number(heldVal) - Number(pubVal);
      const digits = dir === "lower_is_better" ? 4 : 3;
      const sign = diff > 0 ? "+" : "";
      // For higher_is_better, heldout < public (negative diff) means generalization drop.
      // For lower_is_better, heldout > public (positive diff) means generalization drop.
      const worse = dir === "lower_is_better" ? diff > 0.005 : diff < -0.005;
      const better = dir === "lower_is_better" ? diff < -0.005 : diff > 0.005;
      const cls = worse ? "gap-neg" : better ? "gap-pos" : "";
      return (
        `<span class="mono" title="Public ${esc(pubStr)} vs Held-out ${esc(heldStr)} (${esc(heldName)})">${esc(pubStr)} → ${esc(heldStr)}</span> ` +
        `<span class="mono sub ${cls}">(${sign}${diff.toFixed(digits)})</span>`
      );
    }

    return `<span class="mono" title="Public (${esc(pubName || "n/a")}) / Held-out (${esc(heldName || "n/a")})">${esc(pubStr)} / ${esc(heldStr)}</span>`;
  }

  function renderTracks() {
    const el = $("#model-tracks");
    const pills = [
      `<button type="button" class="track-pill" role="tab" aria-selected="${state.trackKey === "all"}" data-mb-track="all"><span>All tracks</span></button>`,
    ];
    for (const t of state.tracks) {
      const k = `${t.arena}/${t.hardware_profile}/${t.suite}`;
      const meta = apin.arenaMeta(t.arena);
      pills.push(
        `<button type="button" class="track-pill" role="tab" aria-selected="${state.trackKey === k}" data-mb-track="${esc(k)}">` +
          `<i class="swatch" style="background:${meta.color}"></i>` +
          `<span>${esc(meta.short)} ${esc(t.hardware_profile)}, ${esc(t.suite)}</span>` +
          `<span class="count-chip">${fmt.int(t.count)}</span></button>`
      );
    }
    el.innerHTML = pills.join("");
  }

  function mergeProtocols(runs) {
    const set = new Set(state.allProtocols);
    for (const r of runs || []) {
      if (r && r.protocol_id) set.add(r.protocol_id);
    }
    if (state.protocolId && state.protocolId !== "all") {
      set.add(state.protocolId);
    }
    state.allProtocols = [...set].sort();
  }

  function renderProtocolFilter() {
    const sel = $("#f-protocol");
    const idSet = new Set(state.allProtocols);
    for (const r of state.runs) {
      if (r && r.protocol_id) idSet.add(r.protocol_id);
    }
    if (state.protocolId && state.protocolId !== "all") {
      idSet.add(state.protocolId);
    }
    const ids = [...idSet].sort();
    const cur = state.protocolId;
    sel.innerHTML =
      '<option value="all">All protocols</option>' +
      ids.map((p) => `<option value="${esc(p)}"${p === cur ? " selected" : ""}>${esc(p)}</option>`).join("");
  }

  function renderTable() {
    const tbl = $("#models-table");
    const banner = $("#models-banner");
    $("#models-count").textContent = `${fmt.int(state.runs.length)} campaign${state.runs.length === 1 ? "" : "s"}`;

    if (state.snapshotNote) {
      banner.textContent = state.snapshotNote;
      banner.hidden = false;
    } else {
      banner.hidden = true;
    }

    if (!state.runs.length) {
      tbl.innerHTML =
        '<thead><tr><th class="num">#</th><th>Model and harness</th><th>Codex</th><th>Status</th><th class="num">Held-out metric</th><th class="num">Public to held-out</th><th class="num">AUARC</th><th class="num">Tokens, cost</th><th class="num">Wall time</th><th>Stopped</th></tr></thead>' +
        '<tbody><tr><td colspan="10" class="empty-state">No recorded campaigns match this selection.</td></tr></tbody>';
      return;
    }

    tbl.innerHTML =
      '<thead><tr><th class="num">#</th><th>Model and harness</th><th>Track</th><th>Codex</th><th>Status</th><th class="num">Held-out metric</th><th class="num">Public to held-out</th><th class="num">AUARC</th><th class="num">Tokens, cost</th><th class="num">Wall time</th><th>Stopped</th></tr></thead><tbody>' +
      state.runs
        .map((r) => {
          const elMeta = ELIGIBILITY_META[r.eligibility] || ELIGIBILITY_META.infra_miss;
          const rankCell = r.rank !== null && r.rank !== undefined ? String(r.rank) : "—";
          const dir = r.metric_direction || "higher_is_better";
          const heldStr = formatMetric(r.heldout_metric_value, dir, r.native_metric_name);
          const tokCost = `${fmt.tokens(r.tokens_total)}${isNum(r.cost_usd) ? ` / ${fmt.usd(r.cost_usd)}` : ""}`;
          const wallStr = `${fmt.dur(r.wall_s_used)} / ${fmt.dur(r.wall_s_cap)}`;
          return (
            `<tr class="clickable" data-open-mb="${esc(r.id)}" tabindex="0">` +
            `<td class="num">${esc(rankCell)}</td>` +
            `<td><div class="model-cell"><span class="model-name">${esc(r.model)}</span>` +
            `<span class="model-sub">${esc(r.harness)}${r.harness_version ? ` ${esc(r.harness_version)}` : ""}, ${fmt.int(r.iterations)} iterations</span></div></td>` +
            `<td>${esc(r.arena)} / ${esc(r.hardware_profile)} / ${esc(r.suite)}</td>` +
            `<td><span class="pill${r.codex_mode === "on" ? " good" : ""}">${esc(r.codex_mode)}</span></td>` +
            `<td>${status(elMeta.tone, elMeta.label)}${r.failure_mode ? `<div class="sub">${esc(r.failure_mode)}</div>` : ""}</td>` +
            `<td class="num"><strong>${esc(heldStr)}</strong> <span class="sub" title="${esc(r.native_metric_name || "")}">${dirArrow(dir)}</span><div class="sub">${esc(r.native_metric_name || "—")}</div></td>` +
            `<td class="num">${formatPublicVsHeldout(r)}</td>` +
            `<td class="num">${isNum(r.auarc) ? fmt.score(r.auarc, 3) : "—"}</td>` +
            `<td class="num">${esc(tokCost)}</td>` +
            `<td class="num">${esc(wallStr)}<div class="sub">${esc(r.budget_tier || "tier unreported")}</div></td>` +
            `<td><span class="tag">${esc(STOP_LABELS[r.stopped_reason] || r.stopped_reason)}</span></td></tr>`
          );
        })
        .join("") +
      "</tbody>";
  }

  async function openCampaignDrawer(id) {
    let data = null;
    const localRow = state.runs.find((r) => r.id === id) || null;
    try {
      if (state.liveAvailable) data = await api.modelBenchDetail(id);
    } catch {
      // A list row still contains the final evaluations.
    }
    if (!data) {
      if (!localRow) return;
      data = {
        campaign: localRow,
        final_heldout: localRow.final_heldout || null,
        final_public: localRow.final_public || null,
        evals: [localRow.final_public, localRow.final_heldout].filter(Boolean),
      };
    }

    const c = data.campaign;
    const held = data.final_heldout;
    const evals = data.evals || [];
    const elMeta = ELIGIBILITY_META[held?.eligibility || (c.infra_status === "infra_error" ? "infra_miss" : "disqualified")] || ELIGIBILITY_META.infra_miss;

    const pair = (k, v) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`;
    const facts = [
      pair("Campaign ID", c.id),
      pair("Model", c.model),
      pair("Harness", `${c.harness}${c.harness_version ? ` (${c.harness_version})` : ""}`),
      pair("Track", `${c.arena} / ${c.hardware_profile} / ${c.suite}`),
      pair("Codex Mode", c.codex_mode),
      pair("Protocol, release", `${c.protocol_id}, ${c.release_id}`),
      pair("Wall Time", `${fmt.dur(c.wall_s_used)} used / ${fmt.dur(c.wall_s_cap)} cap`),
      ...((c.budget_tier || data.meta?.budget_tier) ? [pair("Budget Tier", c.budget_tier || data.meta.budget_tier)] : []),
      ...((isNum(c.continuation_turns) || isNum(data.meta?.continuation_turns))
        ? [pair("Continuation Turns", fmt.int(isNum(c.continuation_turns) ? c.continuation_turns : data.meta.continuation_turns))]
        : []),
      pair("Tokens, cost", `${fmt.int(c.tokens_total)} tokens${isNum(c.cost_usd) ? `, ${fmt.usd(c.cost_usd)}` : ""}`),
      pair("Iterations", fmt.int(c.iterations)),
      pair("Stop Reason", STOP_LABELS[c.stopped_reason] || c.stopped_reason),
      pair("Infra Status", c.infra_status),
      pair("Manifest Digest", c.manifest_digest),
      ...(c.artifact_sha256 ? [pair("Artifact SHA-256", c.artifact_sha256)] : []),
      ...(c.image_digest ? [pair("Image Digest", c.image_digest)] : []),
      pair("Recorded", fmt.date(c.created_at)),
    ];

    const evalRows = evals
      .map((e) => {
        const em = ELIGIBILITY_META[e.eligibility] || ELIGIBILITY_META.infra_miss;
        return (
          `<tr><td class="mono">${esc(e.checkpoint_label)}</td>` +
          `<td><span class="tag">${esc(e.split)}</span></td>` +
          `<td>${status(em.tone, em.label)}</td>` +
          `<td class="num"><strong>${esc(formatMetric(e.native_metric_value, e.metric_direction, e.native_metric_name))}</strong> ${dirArrow(e.metric_direction)}</td>` +
          `<td class="num">${isNum(e.normalized_utility) ? fmt.score(e.normalized_utility, 3) : "—"}</td>` +
          `<td class="num">${isNum(e.auarc) ? fmt.score(e.auarc, 3) : "—"}</td>` +
          `<td class="sub">${esc(e.failure_mode || "—")}</td></tr>`
        );
      })
      .join("");

    const evalsHtml = evals.length
      ? `<div class="drawer-section"><h4>Checkpoint &amp; Split Evaluations</h4>` +
        `<div class="table-scroll"><table class="data"><thead><tr><th>Checkpoint</th><th>Split</th><th>Status</th><th class="num">Native Metric</th><th class="num">Norm Utility</th><th class="num">AUARC</th><th>Failure</th></tr></thead><tbody>${evalRows}</tbody></table></div></div>`
      : "";

    let perCaseHtml = "";
    const cases =
      held && Array.isArray(held.per_case)
        ? held.per_case.filter((cs) => cs && typeof cs === "object" && !Array.isArray(cs))
        : null;
    if (cases && cases.length) {
      const caseRows = cases
        .map(
          (cs) =>
            `<tr><td class="mono">${esc(cs.case_id || cs.case || cs.id || "—")}</td>` +
            `<td class="num">${isNum(cs.score) ? fmt.score(cs.score, 4) : "—"}</td>` +
            `<td class="num">${isNum(cs.wall_s) ? fmt.wall(cs.wall_s) : "—"}</td>` +
            `<td class="sub">${esc(cs.reliability || cs.failure_diagnosis || cs.failure_mode || cs.status || "—")}</td></tr>`
        )
        .join("");
      perCaseHtml =
        `<div class="drawer-section"><h4>Held-Out Per-Case Outcomes</h4>` +
        `<div class="table-scroll"><table class="data"><thead><tr><th>Case</th><th class="num">Score</th><th class="num">Wall</th><th>Outcome</th></tr></thead><tbody>${caseRows}</tbody></table></div></div>`;
    }

    drawer.open({
      title: `${c.model} × ${c.harness}`,
      sub: `${c.arena} / ${c.hardware_profile} / ${c.suite}, codex ${c.codex_mode}`,
      body:
        `<div>${status(elMeta.tone, elMeta.label)}</div>` +
        `<div class="kv">${facts.join("")}</div>` +
        evalsHtml +
        perCaseHtml,
    });
  }

  async function loadData() {
    const seq = ++state.seq;
    const params = {};
    const release = $("#f-release").value;
    if (release !== "all") params.release_id = release;
    if (state.trackKey !== "all") {
      const [arena, hardware_profile, suite] = state.trackKey.split("/");
      params.arena = arena;
      params.hardware_profile = hardware_profile;
      params.suite = suite;
    }
    if (state.codexMode !== "all") params.codex_mode = state.codexMode;
    if (state.protocolId !== "all") params.protocol_id = state.protocolId;

    try {
      const res = await api.modelBench(params);
      if (seq !== state.seq) return;
      state.liveAvailable = true;
      state.tracks = res.tracks || [];
      state.runs = res.runs || [];
      mergeProtocols(state.runs);
      state.snapshotNote =
        state.runs.length === 0
          ? "No campaigns returned for the selected filters."
          : "";
      $("#models-source").textContent = "Live results";
    } catch {
      if (seq !== state.seq) return;
      state.liveAvailable = false;
      try {
        const snap = await apin.getJSON("/data/model_bench_snapshot.json");
        if (seq !== state.seq) return;
        state.tracks = snap.tracks || [];
        const rawSnapRuns = Array.isArray(snap.runs) ? snap.runs.slice() : [];
        mergeProtocols(rawSnapRuns);
        for (const r of rawSnapRuns) if (r.release_id) state.releases.add(r.release_id);
        let runs = rawSnapRuns.filter((r) => release === "all" || r.release_id === release);
        if (state.trackKey !== "all") {
          const [arena, hardware_profile, suite] = state.trackKey.split("/");
          runs = runs.filter(
            (r) => r.arena === arena && r.hardware_profile === hardware_profile && r.suite === suite
          );
        }
        if (state.codexMode !== "all") {
          runs = runs.filter((r) => r.codex_mode === state.codexMode);
        }
        if (state.protocolId !== "all") {
          runs = runs.filter((r) => r.protocol_id === state.protocolId);
        }
        const eligibleRuns = runs.filter(
          (r) => r.eligibility === "eligible" && isNum(r.heldout_metric_value)
        );
        const protoSet = new Set(eligibleRuns.map((r) => r.protocol_id).filter(Boolean));
        const relSet = new Set(eligibleRuns.map((r) => r.release_id).filter(Boolean));
        const comparableCohort = state.trackKey !== "all" && protoSet.size <= 1 && relSet.size <= 1;
        if (comparableCohort) {
          runs.sort((a, b) => {
            const eligible = Number(eligibleRuns.includes(b)) - Number(eligibleRuns.includes(a));
            if (eligible || !eligibleRuns.includes(a)) return eligible;
            return (a.heldout_metric_value - b.heldout_metric_value) * (a.metric_direction === "lower_is_better" ? 1 : -1)
              || a.wall_s_used - b.wall_s_used || b.created_at.localeCompare(a.created_at);
          });
        }
        let rankCounter = 0;
        state.runs = runs.map((r) => {
          const isRankable = r.eligibility === "eligible" && isNum(r.heldout_metric_value);
          return {
            ...r,
            rank: comparableCohort && isRankable ? ++rankCounter : null,
          };
        });
        state.snapshotNote = snap.note || "Offline snapshot.";
      } catch {
        if (seq !== state.seq) return;
        state.tracks = [];
        state.runs = [];
        state.snapshotNote = "Offline snapshot. Live campaigns could not be loaded.";
      }
      $("#models-source").textContent = "Offline snapshot";
    }

    for (const r of state.runs) if (r.release_id) state.releases.add(r.release_id);
    const select = $("#f-release");
    select.replaceChildren(new Option("All releases", "all"));
    for (const id of [...state.releases].sort()) select.add(new Option(id, id));
    select.value = release;
    renderTracks();
    renderProtocolFilter();
    renderTable();
  }

  document.addEventListener("click", (e) => {
    const trBtn = e.target.closest("[data-mb-track]");
    if (trBtn) {
      state.trackKey = trBtn.getAttribute("data-mb-track");
      loadData();
      return;
    }
    const row = e.target.closest("[data-open-mb]");
    if (row) {
      openCampaignDrawer(row.getAttribute("data-open-mb"));
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const row = e.target.closest && e.target.closest("tr[data-open-mb]");
    if (!row) return;
    e.preventDefault();
    openCampaignDrawer(row.getAttribute("data-open-mb"));
  });

  $("#f-codex").addEventListener("change", (e) => {
    state.codexMode = e.target.value;
    loadData();
  });
  $("#f-protocol").addEventListener("change", (e) => {
    state.protocolId = e.target.value;
    loadData();
  });

  $("#f-release").addEventListener("change", loadData);

  $("#mb-cli").innerHTML = cmd([
    "uv run apin bench-bundle --lane posterior/cpu-1/frontier --release v3-bench-r1 --tier quick --out ./bench_ws",
    "uv run apin model-bench --model starter --smoke-starter --tier quick --out-json starter.json",
    'uv run apin model-bench --model "$MODEL" --harness "$HARNESS" --tier quick --codex off --out-json campaign.json --agent-cmd "$AGENT"',
  ].join("\n"));

  loadData();
})();
