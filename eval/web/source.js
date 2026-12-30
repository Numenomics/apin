"use strict";

/* Where a model comes from: its provenance, the way each sampler reaches it, and its source.
 *
 *   provenance(row)          { id, label, text }, or null for models outside the Stan suites
 *   isSealed(row)            true for every held-out target, whatever the data says
 *   mode(id, cell)           { name, text } of a sampler's access to the model, or null
 *   doc(id, text, title)     a link to the page of the docs that explains a term
 *   panel(row, bundle)       HTML of the source tab; bundle is model_sources.json, null or an Error
 *   parity(row, bundle)      one sentence about the BridgeStan check, or ""
 *   playgroundUrl(row, bundle, raw)  a promise of the deep link, or null
 *
 * A held-out target never reaches the bundle lookup, so a bad bundle cannot show its source.
 * eval/scripts/export_public_model_sources.py keeps such sources out of the bundle as well. */
const EvalSource = (() => {
  const DOCS = "https://numenomics.com/docs/";
  const PLAYGROUND = DOCS + "playground/";
  // The docs explain these subjects. This page links to them and keeps one line on each.
  const docs = {
    passes: { path: "compiler/passes/", name: "Compiler Pipeline",
      text: "What White-Box and Native rewrite. The passes remove or reparameterize parameters exactly." },
    certificates: { path: "compiler/certificates/", name: "Certificates & Lean 4",
      text: "What is proven and what is tested. Lean 4 checks the rewrite rules, not the lowering to Rust." },
    cascade: { path: "compiler/passes/#compile-time-passes-and-cascade-runtime", name: "Cascade runtime",
      text: "What the sampler does at run time. It fits step sizes, mass matrices and partial non-centering." },
    importStan: { path: "tooling/cli/#import-stan", name: "import-stan", text: "How a .stan file becomes .num source" },
    syntax: { path: "language/syntax/", name: ".num syntax", text: "How to write a model in .num" },
  };
  const SEALED = new Set([
    "val_rotated_multidriver_funnel_16d", "val_twisted_banana_12d", "val_logistic_tail_bimodal_8d",
    "holdout_crossed_hierarchy_20d", "holdout_skew_anisotropic_64d", "holdout_laplace_multimodal_10d",
    "pdb_lotka_volterra", "pdb_radon_variable_intercept_slope_noncentered",
  ]);
  const esc = (v) => String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

  const doc = (id, text = esc(docs[id].name), title = docs[id].text) =>
    `<a class="doc" href="${DOCS}${docs[id].path}" target="_blank" rel="noopener" title="${esc(title)}">${text}</a>`;

  const isPrivate = (target) => /(?:^|[^a-z0-9])priv(?:ate)?[_-]/i.test(target);
  const isSealed = ({ target = "", split = "", suite, sealed_holdout }) => suite == null || suite < 2
    ? sealed_holdout === true || SEALED.has(target) || SEALED.has("pdb_" + target) || isPrivate(target) || isPrivate(split) ||
      /^(?:pdb_)?(?:val|holdout)_/i.test(target) || /(?:^|_)(?:val|holdout)$/i.test(split)
    : sealed_holdout === true || isPrivate(target);

  // Three kinds of CPU model. Rotated ones are public: only the last kind may be called held out.
  const kinds = {
    standard: {
      label: "Untransformed public Stan",
      noun: "untransformed public Stan model",
      text: "Canonical untransformed Stan model and .num parity model. The full .stan and .num source is inspectable.",
    },
    rotated: {
      label: "Affine-rotated public",
      noun: "affine-rotated public benchmark",
      text: "A public benchmark. A random orthogonal or affine reparameterization is applied to prevent model-name memorization. White-box compiles the structure before the rotation, while black-box samplers see the rotated density.",
    },
    sealed: {
      label: "Private holdout (sealed)",
      noun: "private holdout model",
      text: "Evaluation-only model held outside public repos to prevent test-set leakage. No source or data ships in this bundle (build-time verified).",
    },
    // Two sealed targets are older public PosteriorDB programs, so "outside public repos" would be untrue.
    withheld: {
      label: "Private holdout (sealed)",
      noun: "private holdout model",
      text: "Evaluation-only model, held out while Cascade was being developed. No source or data ships in this bundle (build-time verified).",
    },
  };
  function provenance(row) {
    if (isSealed(row)) return { id: "sealed", ...(isPrivate(row.target) ? kinds.sealed : kinds.withheld) };
    if (row.suite > 1) return null;
    const id = row.target.startsWith("pdb_") ? "standard" : /^(exact|ill_cond|student_t_mix|friends|bnn)_/.test(row.target) ? "rotated" : null;
    return id && { id, ...kinds[id] };
  }
  // How many models of each kind a table holds, such as "13 untransformed public Stan models and 2 private holdout models".
  function composition(rows) {
    const found = rows.map(provenance);
    return ["standard", "rotated", "sealed"].map((id) => found.filter((p) => p?.id === id)).filter((all) => all.length)
      .map((all) => `${all.length} ${all[0].noun}${all.length === 1 ? "" : "s"}`).join(", ").replace(/, (?=[^,]*$)/, " and ");
  }

  const modes = {
    black: { name: "Black-Box", text: "Reads only the log density and gradient of the Stan program" },
    white: { name: "White-Box", text: "Imports the Stan program and compiles it to .num" },
    native: { name: "Native", text: "Runs the model written directly in .num" },
  };
  // How each other sampler evaluates the same program. All of them see density and gradient only.
  const routes = [
    [/^(nutpie|walnutpie)/, "through BridgeStan"],
    [/^cmdstan|^pathfinder/, "through CmdStan's own build"],
    [/^stanli/, "through Stanli's own build"],
    [/^(numpyro|blackjax)/, "through a JAX port checked against BridgeStan"],
  ];
  function mode(id, cell) {
    if (cell?.gpu) return null;
    const contract = { whitebox: "white", blackbox: "black", native: "native" }[cell?.access_contract] ??
      /^cascade_v06_(white|black)box/.exec(id)?.[1];
    if (contract) return { kind: contract, ...modes[contract] };
    const route = routes.find(([pattern]) => pattern.test(id))?.[1];
    return route ? { kind: "black", name: "Black-Box", text: `${modes.black.text}, ${route}` } : null;
  }

  /* ---------- reading a model ---------- */
  const words = {
    num: {
      keyword: "module import from use model plate seq observe potential emit let if else for in fn def return",
      type: "real positive unit interval int index simplex ordered chol_corr",
    },
    stan: {
      keyword: "functions data transformed parameters model generated quantities for in while if else return target print reject break continue",
      type: "int real void vector row_vector matrix array simplex ordered positive_ordered unit_vector cholesky_factor_corr cholesky_factor_cov corr_matrix cov_matrix lower upper offset multiplier",
    },
  };
  const token = /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/)|"(?:[^"\\\n]|\\.)*"|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([A-Za-z_]\w*)|[\s\S]/g;
  // Colours comments, numbers, keywords and types. Every character of the text is escaped.
  function highlight(text, language) {
    const sets = Object.entries(words[language]).map(([kind, list]) => [kind, new Set(list.split(" "))]);
    return text.replace(token, (whole, comment, number, word) => {
      const kind = comment ? "comment" : number ? "number" : word ? sets.find(([, set]) => set.has(word))?.[0] : null;
      return kind ? `<span class="tok-${kind}">${esc(whole)}</span>` : esc(whole);
    });
  }

  const kilobytes = (n) => n < 1024 ? `${n} bytes` : `${(n / 1024).toFixed(n < 10240 ? 1 : 0)} KB`;
  const entryOf = (row, bundle) => isSealed(row) || !Object.hasOwn(bundle?.models ?? {}, row.target) ? null : bundle.models[row.target];
  const link = (file, text) => `<a href="${esc(file.url)}" target="_blank" rel="noopener">${text}</a>`;

  function code(language, file) {
    return `<figure class="code"><figcaption><b>.${language}</b> ${link(file, esc(file.path))}
        <button type="button" data-copy="${language}">Copy</button></figcaption>
      <pre tabindex="0" aria-label="${language === "num" ? "Numenomics" : "Stan"} source"><code>${highlight(file.text.trimEnd(), language)}</code></pre></figure>`;
  }
  function dataLine(data) {
    if (!data) return "";
    const where = data.path ? `${link(data, esc(data.path))}, ${kilobytes(data.bytes)}.` : `${link(data, "Not included")}.`;
    const shape = (data.shape ?? []).map(([name, size]) => `<code>${esc(name)}</code> ${esc(size)}`).join(", ");
    return `<div><dt>Data</dt><dd>${where} ${esc(data.note ?? "")}${shape ? `<small>${shape}</small>` : ""}</dd></div>`;
  }
  const small = (x) => { const [m, e] = x.toExponential(1).split("e"); return x === 0 ? "0" : `${m} × 10<sup>${e.replace("-", "−").replace("+", "")}</sup>`; };
  const first = (o, ...keys) => keys.map((k) => o[k]).find((x) => typeof x === "number" && Number.isFinite(x));
  function parity(row, bundle) {
    if (isSealed(row)) return "";
    const receipt = row.parity_receipt ?? entryOf(row, bundle)?.parity;
    if (!receipt) return "";
    if (receipt.stale) return "The .num source changed after its last recorded BridgeStan check, so no numbers are shown.";
    const errors = [
      ["log density", first(receipt, "max_lp_rel", "max_lp_rel_err")],
      ["gradient", first(receipt, "max_grad_rel", "max_grad_rel_err")],
      ["parameters", first(receipt, "max_theta_err")],
    ].filter(([, x]) => x !== undefined).map(([name, x]) => `${name} ${small(x)}`);
    if (!errors.length) return "";
    const probes = receipt.n_probes;
    const settings = [Number.isInteger(probes) && probes >= 0 && `${probes} probes`, "<code>propto=False</code>", "<code>jacobian=True</code>"].filter(Boolean).join(", ");
    return `The .num model matches the .stan program in BridgeStan. Largest error: ${errors.join(", ")} (${settings}).`;
  }

  const card = (title, text) => `<div class="sealed-card"><b>${title}</b><p>${text}</p></div>`;
  function panel(row, bundle) {
    if (isSealed(row)) return card(esc(provenance(row).label), esc(provenance(row).text));
    if (bundle instanceof Error) return card("The sources did not load", `<button type="button" data-retry="sources">Try again</button>`);
    if (!bundle) return `<p class="caption" role="status">Loading the source…</p>`;
    const entry = entryOf(row, bundle);
    if (entry?.generated) return card("Generated program", `The harness writes this network's Stan program for each run. ${link(entry.generated, esc(entry.generated.path))} builds it.`);
    if (!entry) return card("No source in this bundle", "This page ships sources only for the public CPU models that it lists by name.");
    const files = ["num", "stan"].filter((language) => entry[language]);
    const check = parity(row, bundle);
    const play = !entry.num ? "" : `<p class="play"><a class="action" data-playground="${esc(row.target)}" href="${PLAYGROUND}" target="_blank" rel="noopener">Open in Playground</a>
      <span>${entry.data?.inline ? "Opens the .num model with its data." : `Opens the .num model without data. ${entry.data?.bytes ? `The file is ${kilobytes(entry.data.bytes)}.` : esc(entry.data?.note)}`}${entry.data?.rebased ? ` Indexes in ${entry.data.rebased.map((x) => `<code>${esc(x)}</code>`).join(", ")} start at 0 there and at 1 in the file.` : ""}</span></p>`;
    return `${play}<div class="codes codes-${files.length}">${files.map((language) => code(language, entry[language])).join("")}</div>
      <dl class="facts">${entry.num ? "" : `<div><dt>.num</dt><dd>No .num version of this model is published yet.</dd></div>`}${dataLine(entry.data)}
      ${check ? `<div><dt>Parity</dt><dd>${check} ${bundle.parity ? link(bundle.parity, "All receipts") + "." : ""}</dd></div>` : ""}</dl>`;
  }
  const textOf = (row, bundle, language) => entryOf(row, bundle)?.[language]?.text ?? null;

  /* ---------- the playground link ---------- */
  function payload(row, bundle, name = row.target) {
    const entry = entryOf(row, bundle);
    if (!entry?.num) return null;
    const { data } = entry;
    const note = data?.inline
      ? data.rebased && `Changed from 1-based to 0-based indexes: ${data.rebased.join(", ")}.`
      : `The data is not included${data?.bytes ? ` because the file is ${kilobytes(data.bytes)}` : ""}. ${data?.note ?? ""} See ${data?.url ?? entry.num.url}`;
    return { name, source: entry.num.text, ...(data?.inline && { data: data.inline }), ...(note && { note }) };
  }
  function base64url(bytes) {
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(text).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
  }
  // `#v1=` is deflate-raw. `#v1-raw=` is the same JSON uncompressed, for browsers without CompressionStream.
  async function playgroundUrl(row, bundle, { name, Compressor = globalThis.CompressionStream } = {}) {
    const content = payload(row, bundle, name);
    if (!content) return null;
    const bytes = new TextEncoder().encode(JSON.stringify(content));
    try {
      const packed = new Blob([bytes]).stream().pipeThrough(new Compressor("deflate-raw"));
      return `${PLAYGROUND}#v1=${base64url(new Uint8Array(await new Response(packed).arrayBuffer()))}`;
    } catch {
      return `${PLAYGROUND}#v1-raw=${base64url(bytes)}`;
    }
  }

  return { SEALED, docs, doc, isSealed, provenance, composition, kinds, mode, highlight, panel, parity, textOf, payload, playgroundUrl };
})();
if (typeof module !== "undefined") module.exports = EvalSource;
