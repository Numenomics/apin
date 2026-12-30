"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const { inflateRawSync } = require("node:zlib");
const Source = require("../web/source.js");
const bundle = require("../web/data/model_sources.json");

const row = (target, extra) => ({ target, suite: 0, split: "v08_dev", ...extra });
const PRIVATE_ID = "priv" + "_test_model";
const text = (html) => html.replace(/<[^>]+>/g, "").replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&quot;", '"').replaceAll("&amp;", "&");

test("a held-out target shows no source, even when the bundle has one", async () => {
  const entry = bundle.models.pdb_garch11;
  const held = [
    ...[...Source.SEALED].map((id) => row(id)), row(PRIVATE_ID), row("pdb_" + PRIVATE_ID), row("lotka_volterra"),
    row("pdb_garch11", { sealed_holdout: true }), row("pdb_arma11", { split: "posteriordb_holdout" }), row("holdout_new_3d"),
  ];
  for (const r of held) {
    const leaky = { ...bundle, models: { ...bundle.models, [r.target]: entry } };
    const html = Source.panel(r, leaky);
    assert.match(html, /Private holdout \(sealed\)/, r.target);
    assert.doesNotMatch(html, /<pre|data-playground|data-copy|github/, r.target);
    assert.equal(Source.provenance(r).id, "sealed");
    assert.equal(Source.textOf(r, leaky, "num"), null);
    assert.equal(Source.parity(r, leaky), "");
    assert.equal(await Source.playgroundUrl(r, leaky), null);
  }
  // Only a model that is private really lives outside public repositories.
  assert.match(Source.provenance(row(PRIVATE_ID)).text, /outside public repos/);
  assert.doesNotMatch(Source.provenance(row("pdb_lotka_volterra")).text, /outside public repos/);
});

test("provenance names the plain Stan programs and the rotated ones", () => {
  assert.equal(Source.provenance(row("pdb_garch11")).label, "Untransformed public Stan");
  for (const id of ["exact_funnel_10d", "friends_hmm_regime", "bnn_diabetes_tanh3"])
    assert.equal(Source.provenance(row(id)).label, "Affine-rotated public");
  assert.equal(Source.provenance(row("two_moons", { suite: 3 })), null);
  assert.equal(Source.provenance(row("my_upload")), null);
  // The transfer suite is public, although its release calls it out of distribution.
  assert.equal(Source.isSealed(row("pdb_gdsem_heteroscedastic", { split: "v08_orthogonal", sealed_holdout: false })), false);
});

test("rotated benchmarks are public and only private holdouts are called held out", () => {
  for (const id of ["exact_funnel_10d", "friends_hmm_regime", "bnn_diabetes_tanh3", "pdb_garch11"]) {
    const { label, noun, text: about } = Source.provenance(row(id));
    assert.match(label, /public/i);
    assert.match(noun, /public/);
    assert.doesNotMatch(`${label} ${noun} ${about}`, /hidden|holdout|held.out|sealed|secret|private/i, id);
  }
  assert.equal(Source.composition([row("pdb_garch11"), row("pdb_diamonds"), row("exact_funnel_10d"), row("pdb_lotka_volterra")]),
    "2 untransformed public Stan models, 1 affine-rotated public benchmark and 1 private holdout model");
  assert.equal(Source.composition([row("pdb_garch11"), row(PRIVATE_ID)]), "1 untransformed public Stan model and 1 private holdout model");
  assert.equal(Source.composition([row("two_moons", { suite: 3 })]), "");
});

test("modes follow the recorded contract, then how the peer reaches the program", () => {
  assert.equal(Source.mode("numenomics", { access_contract: "whitebox" }).name, "White-Box");
  assert.equal(Source.mode("cascade_v06_blackbox", {}).name, "Black-Box");
  assert.equal(Source.mode("native", { access_contract: "native" }).name, "Native");
  assert.match(Source.mode("nutpie", {}).text, /BridgeStan/);
  assert.match(Source.mode("cmdstan_diag_e", {}).text, /CmdStan's own build/);
  assert.equal(Source.mode("numenomics", {}), null);
  assert.equal(Source.mode("blackjax_nuts_t4", { gpu: true, access_contract: "whitebox" }), null);
});

test("highlighting keeps every character and escapes it", () => {
  for (const [id, model] of Object.entries(bundle.models))
    for (const language of ["num", "stan"])
      if (model[language]) assert.equal(text(Source.highlight(model[language].text, language)), model[language].text, id);
  const hostile = '// </span><script>alert("1")</script>\nreal<lower=0> x; /* <b> */ y = "<i>";';
  const html = Source.highlight(hostile, "stan");
  assert.equal(text(html), hostile);
  assert.doesNotMatch(html, /<(?!\/?span)/);
});

test("the source panel shows both languages, their files and the parity check", () => {
  const html = Source.panel(row("pdb_eight_schools_centered"), bundle);
  assert.equal(html.match(/<pre /g).length, 2);
  assert.match(html, /blob\/main\/models\/num\/eight_schools_centered\.num/);
  assert.match(html, /data-copy="num"[\s\S]*data-copy="stan"/);
  assert.match(html, /Open in Playground/);
  assert.match(html, /16 probes, <code>propto=False<\/code>, <code>jacobian=True<\/code>/);
  const staleBundle = {
    ...bundle,
    models: {
      ...bundle.models,
      friends_hmm_regime: {
        ...bundle.models.friends_hmm_regime,
        parity: { ...bundle.models.friends_hmm_regime.parity, stale: true },
      },
    },
  };
  assert.match(Source.panel(row("friends_hmm_regime"), staleBundle), /changed after its last recorded BridgeStan check/);
  assert.doesNotMatch(Source.panel(row("friends_hmm_regime"), bundle), /changed after its last recorded BridgeStan check/);
  const stanOnly = Source.panel(row("friends_pk_ode_hier"), bundle);
  assert.equal(stanOnly.match(/<pre /g).length, 1);
  assert.doesNotMatch(stanOnly, /Open in Playground/);
  assert.match(Source.panel(row("pdb_garch11"), null), /Loading/);
  assert.match(Source.panel(row("pdb_garch11"), new Error("offline")), /data-retry/);
  assert.match(Source.panel(row("toString"), bundle), /No source in this bundle/);
});

test("the playground link carries the model and compact data, or says why not", async () => {
  const read = (url) => {
    const [, kind, code] = /^https:\/\/numenomics\.com\/docs\/playground\/#(v1|v1-raw)=([\w-]+)$/.exec(url);
    const bytes = Buffer.from(code, "base64url");
    return { kind, ...JSON.parse(kind === "v1" ? inflateRawSync(bytes) : bytes) };
  };
  const r = row("pdb_roaches_zinb");
  const packed = read(await Source.playgroundUrl(r, bundle, { name: "Roaches – ZINB" }));
  assert.equal(packed.kind, "v1");
  assert.equal(packed.name, "Roaches – ZINB");
  assert.equal(packed.source, bundle.models.pdb_roaches_zinb.num.text);
  assert.deepEqual(packed.data, bundle.models.pdb_roaches_zinb.data.inline);
  assert.match(packed.note, /0-based indexes: building/);
  const raw = read(await Source.playgroundUrl(r, bundle, { name: "Roaches – ZINB", Compressor: undefined }));
  assert.equal(raw.kind, "v1", "a missing option falls back to the browser's own stream");
  const plain = read(await Source.playgroundUrl(r, bundle, { name: "Roaches – ZINB", Compressor: null }));
  assert.equal(plain.kind, "v1-raw");
  assert.deepEqual({ ...plain, kind: 0 }, { ...packed, kind: 0 });
  const large = read(await Source.playgroundUrl(row("pdb_bym2_offset_only"), bundle));
  assert.equal("data" in large, false);
  assert.match(large.note, /not included[\s\S]*https:\/\/github\.com\/Numenomics\/apin\/blob\/main\/models\/data\/SOURCES\.md/);
  assert.match(read(await Source.playgroundUrl(row("pdb_varying_intercepts"), bundle)).note, /105 KB[\s\S]*varying_intercepts\.json/);
});
