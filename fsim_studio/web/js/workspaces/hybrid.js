// Composer shelf panels for the hybrid waveguide structure (wg-ui-2): the coupling ON / OFF readout pair, the ranked
// "Numbers to look at" panel and the mode-profile panel. Shown when the structure's registry entry draws with the
// hybrid_waveguide viewer. No physics here: the run scalars come from POST /api/compose/run (both coupling states, the
// second one from the server cache once it has run), the chain stages from POST /api/compose/hybrid and the |E|^2 maps
// from POST /api/compose/mode_profile. Good / poor ranges are class judgement, not sourced, and say so.
import { h, clear } from "../ui/dom.js";
import { icon } from "../ui/icons.js";
import { tagChip, normTag, widest } from "../ui/tagChip.js";
import { tex, richText } from "../ui/math.js";
import { fmt, isNum } from "../ui/format.js";
import { skeleton } from "../ui/controls.js";
import { chartCard } from "../charts/chartCard.js";
import { baseLayout } from "../charts/theme.js";

export const HYBRID_VIZ = "hybrid_waveguide";
const clone = (x) => JSON.parse(JSON.stringify(x));
const COUPLING_SOURCE = "coupling switch in the Composer (OFF: counterfactual, same dot with no guided-mode coupling)";

/** The coupling state (1 on, 0 off) a spec asks for; the registry default is ON. */
export function couplingOf(spec) {
  const l = spec?.structure?.params?.coupling;
  const v = l && typeof l === "object" ? l.value : l;
  return v === undefined || v === null ? 1 : Number(v) === 0 ? 0 : 1;
}

/** The spec with the coupling leaf set (tag A: a switch, not a measured number). */
export function withCoupling(spec, on) {
  const s = clone(spec);
  s.structure.params = s.structure.params || {};
  // keep the card's own leaf (tag, source) and change only the value, so ON -> OFF -> ON is the same spec (cache hits)
  const old = s.structure.params.coupling;
  s.structure.params.coupling = old && typeof old === "object" ? { ...old, value: on ? 1 : 0 } : { value: on ? 1 : 0, unit: "1", tag: "A", source: COUPLING_SOURCE };
  return s;
}

/** Everything but the coupling switch: two specs with the same key are the two states of one device. */
function deviceKey(spec) {
  const s = clone(spec);
  if (s.structure?.params) delete s.structure.params.coupling;
  return JSON.stringify(s);
}

// Ranked list (brief section 6): rank, what it reads as, class-judgement good / poor, what limits it.
const RANKS = [
  { id: "B_chip", rank: 1, tex: String.raw`B_{\mathrm{chip}}`, what: "Probability that a trigger puts a photon at the mesh input",
    good: "above 0.5", poor: "below 0.1", limit: "The smallest stage of the chain; an n-photon experiment scales as its n-th power." },
  { id: "hom", rank: 2, tex: String.raw`V_{\mathrm{HOM}}`, what: "Photon indistinguishability (corrected and raw)",
    good: "above 0.95", poor: "below 0.8", limit: "Pure dephasing, the phonon sideband (Z² unless filtered), spectral diffusion, timing jitter, temperature: the emitter, not the waveguide." },
  { id: "g2", rank: 3, tex: String.raw`g^{(2)}(0)`, what: "Multi-photon probability (intrinsic and raw)",
    good: "below 0.02", poor: "above 0.1", limit: "Re-excitation and background; linear loss does not change it, but the raw value worsens as the brightness falls against dark counts." },
  { id: "beta", rank: 4, tex: String.raw`\beta`, what: "Share of the emission into the beam mode (both directions)",
    good: "above 0.9", poor: "below 0.5", limit: "Mode area, group index and dot position, and the entered background leak F_bg: the dominant uncertainty (the interval spans its class range)." },
  { id: "eta_t", rank: 5, tex: String.raw`\eta_{\mathrm t}`, what: "Transfer from the III-V mode to the chip mode",
    good: "above 0.9", poor: "below 0.5", limit: "Taper length against the supermode gap, tip width, lateral misalignment." },
  { id: "F_wg", rank: 6, tex: String.raw`F_{\mathrm{wg}}`, what: "Purcell effect of the guide, and the lifetime it buys",
    good: "of order 1 or more", poor: "much below F_bg", limit: "Mode area; a faster decay also raises the overlap I." },
  { id: "eta_prop", rank: 7, tex: String.raw`\eta_{\mathrm{prop}}`, what: "On-chip propagation",
    good: "above 0.9", poor: "below 0.5", limit: "Sidewall scattering, the length of the run, mesh depth." },
  { id: "section", rank: 8, tex: String.raw`n_{\mathrm{eff}},\ n_{\mathrm g},\ \Gamma_{\mathrm{LN}}`, what: "What the chip cross-section is doing",
    good: "single TE mode; LN share as designed", poor: "multimode, or near cut-off", limit: "Geometry." },
  { id: "vpil", rank: 9, tex: String.raw`V_\pi L`, what: "Modulator strength set by the LN share",
    good: "lower is better", poor: "", limit: "Electro-optic overlap, electrode gap, wavelength; a room-temperature lower bound." },
  { id: "rate", rank: 10, tex: String.raw`R_{\mathrm{det}}`, what: "Detected rate, the end of the chain",
    good: "", poor: "", limit: "Everything above, then the detector efficiency." },
];

export function createHybrid({ api, name = () => "composed", onPair = () => {}, current = () => null }) {
  const H = { key: null, runs: { 1: null, 0: null }, chain: null, modes: null, jobs: [], inflight: {}, seq: 0, open: false };
  const el = h("section.hybrid", { hidden: true, "aria-label": "Waveguide coupling", dataset: { hybrid: "1" } });
  const pairHost = h("div.hy-pair-host");
  const numHost = h("div.hy-num-host");
  const modeHost = h("div.hy-mode-host");
  el.append(pairHost, numHost, modeHost);
  const charts = {};
  for (const sec of ["beam", "chip"]) {
    charts[sec] = chartCard({
      title: sec === "beam" ? "Mode profile: III-V beam on the chip" : "Mode profile: chip guide", height: 240,
      build: () => buildMode(sec), table: () => modeTable(sec), filename: () => `mode-${sec}`,
    });
    charts[sec].el.dataset.chart = `mode-${sec}`;
  }

  const cancelJobs = () => { for (const j of H.jobs) { try { j.cancel(); } catch { /* gone */ } } H.jobs = []; H.inflight = {}; };

  function reset(key) {
    cancelJobs();
    H.seq += 1;
    H.key = key; H.runs = { 1: null, 0: null }; H.chain = null; H.modes = null; H.err = null; H.invalid = null;
  }

  /** Spec changed: keep the cached pair when only the coupling moved. */
  function sync(spec, active) {
    el.hidden = !active;
    if (!active) { if (H.key) reset(null); return; }
    const k = deviceKey(spec);
    if (k !== H.key) { reset(k); render(spec); }
  }

  /** A point run finished (state = its coupling): record it, then fill the other state, the chain and the modes. */
  async function afterRun(spec, run) {
    if (!run?.scalars) return;
    const k = deviceKey(spec);
    if (k !== H.key) reset(k);
    const st = couplingOf(spec);
    H.runs[st] = run;
    // the engine's own verdict: an invalid run (no guided mode, absorbing beam, ...) carries its named reason; no chain or modes
    if (run.scalars.valid === false) {
      H.invalid = (run.scalars.invalid_reasons || []).join("; ") || "the run is invalid for this geometry";
      render(spec);
      return;
    }
    render(spec);
    const seq = H.seq;
    // one job per (device, what) at a time: a second afterRun (the other state's run, a re-run) awaits the same promise
    const job = (k, url, body) => {
      if (!H.inflight[k]) { const j = api.submitJob(url, body); H.jobs.push(j); H.inflight[k] = j.promise; }
      return H.inflight[k];
    };
    // the chain (both states from one response) and the cross-sections do not depend on the switch: always ask with the
    // ON spec, so ON and OFF share one server cache entry
    const onSpec = withCoupling(spec, true);
    try {
      const other = 1 - st;
      if (!H.runs[other]) {
        const r = await job(`run:${other}`, "/api/compose/run", { spec: withCoupling(spec, other === 1), mode: "point", name: name() });
        if (seq !== H.seq) return;
        if (!H.runs[other]) { H.runs[other] = r.result; render(spec); onPair(); }
      }
      if (!H.chain && !H.invalid) {
        const r = await job("chain", "/api/compose/hybrid", { spec: onSpec });
        if (seq !== H.seq) return;
        if (!H.chain && !H.invalid) {
          H.chain = r.result;
          if (H.chain?.incompatible) { H.invalid = H.chain.incompatible; H.chain = null; render(spec); return; }
          render(spec);
          onPair();
        }
      }
      if (H.invalid) return;
      if (!H.modes) {
        const r = await job("modes", "/api/compose/mode_profile", { spec: onSpec });
        if (seq !== H.seq) return;
        if (!H.modes) { H.modes = r.result; render(spec); }
      }
    } catch (e) {
      if (seq !== H.seq || e?.body?.error?.kind === "cancelled") return;
      H.err = e.message || String(e);
      render(spec);
    }
  }

  /** The stored result of a coupling state, when it has run (the toggle shows it at once). */
  const runOf = (st) => H.runs[st] || null;

  /** Chain stage probabilities for the emission animator (ON state; OFF sends every photon to free space via beta = 0). */
  function stages() {
    const on = H.chain?.on;
    if (!on || ![on.f_dir, on.eta_t, on.eta_prop].every(isNum)) return null;
    return { f_dir: on.f_dir, eta_t: on.eta_t, eta_prop: on.eta_prop, eta_chip: on.eta_chip };
  }

  // ---------------------------------------------------------------- rendering
  let lastSpec = null;
  function render(spec) {
    lastSpec = spec || lastSpec;
    if (H.invalid) {
      const note = (title) => [h("header.hy-head", h("h3.engrave", title)), h("p.hy-invalid", { role: "status" }, icon("warn", { size: 14 }), h("span", richText(`Not computed: ${H.invalid}`)))];
      clear(pairHost).append(...note("Coupling ON vs OFF"));
      clear(numHost).append(...note("Numbers to look at"));
      clear(modeHost).append(...note("Mode profiles"));
      return;
    }
    renderPair(lastSpec);
    renderNumbers();
    renderModes();
  }

  // the engine's provenance key of the brightness is B_first_lens (B_lens is its scalar alias)
  const provOf = (run, key) => key === "B_lens" ? (run?.provenance?.B_first_lens ?? run?.provenance?.B_lens) : run?.provenance?.[key];
  const tagOf = (run, key) => normTag(provOf(run, key)?.tag) || normTag(run?.tag_chain);
  /** eta_coupler_out < 1 (the chain's engine key): the light is taken off chip, so B is the number after the out-coupler. */
  const offChip = () => { const x = H.chain?.on?.eta_coupler_out; return isNum(x) && x < 1; };
  const bTex = () => offChip() ? String.raw`B_{\mathrm{chip,out}}` : String.raw`B_{\mathrm{chip}}`;
  /** The engine's B_lens = n_ph eta_pol beta eta_out T_NA Z_filt (T_NA = 1 here; eta_out = eta_chip,out), factor by factor. */
  const bSub = (s) => {
    const c = H.chain?.on;
    const parts = [`$n_{\\mathrm{ph}}$ ${fmt(s.n_ph)}`, `$\\eta_{\\mathrm{pol}}$ ${fmt(s.eta_pol)}`, `$\\beta$ ${fmt(s.beta)}`,
      `$\\eta_{\\mathrm{chip,out}}$ ${fmt(s.eta_out)}`, `$Z_{\\mathrm{filt}}$ ${fmt(s.Z_filt)}`];
    const split = c && isNum(c.eta_chip) && isNum(c.eta_coupler_out)
      ? ` ($\\eta_{\\mathrm{chip,out}} = \\eta_{\\mathrm{chip}}\\,\\eta_{\\mathrm{coup,out}}$ = ${fmt(c.eta_chip)} × ${fmt(c.eta_coupler_out)})` : "";
    return richText(`${parts.join(" · ")}${split}`);
  };
  const val = (v, unit, tag, opts = {}) => h("span.hy-v", { dataset: { value: isNum(v) ? String(v) : "" } },
    h("span.hy-num", isNum(v) ? fmt(v, opts) : "n/a"), unit ? h("span.hy-unit", unit) : null, tag ? tagChip(tag, { size: "sm" }) : null);
  const pending = () => h("span.hy-pending", "computing");

  function renderPair(spec) {
    const st = couplingOf(current() || spec);
    const on = H.runs[1]?.scalars, off = H.runs[0]?.scalars;
    const ratio = H.chain?.off?.tau_ratio_off_on;
    const rows = [
      ["tau", tex(String.raw`\tau`), "ps", (s) => s.tau_ps, "tau_ps"],
      ["beta", tex(String.raw`\beta`), "", (s) => s.beta, "beta"],
      ["B_chip", offChip() ? h("span", tex(bTex()), h("span.hy-k", " after the out-coupler")) : tex(bTex()), "per pulse", (s) => s.B_lens, "B_lens"],
      ["g2", tex(String.raw`g^{(2)}(0)`), "", (s) => s.g2_0, "g2_0"],
      ["hom_I", tex(String.raw`I_{\mathrm{HOM}}`), "", (s) => s.hom_I, "hom_I"],
      ["hom_V_raw", tex(String.raw`V_{\mathrm{raw}}`), "", (s) => s.hom_V_raw, "hom_V_raw"],
    ];
    const cell = (run, s, f, key, unit, state) => h("td", { dataset: { state } }, s ? val(f(s), unit, tagOf(run, key)) : pending());
    const table = h("table.hy-pair", { dataset: { active: st ? "on" : "off" } },
      h("thead", h("tr", h("th", "Quantity"), h("th", { class: st ? "is-active" : "" }, "Coupling ON"), h("th", { class: st ? "" : "is-active" }, "OFF (counterfactual)"))),
      h("tbody", rows.map(([id, lab, unit, f, key]) => h("tr", { dataset: { row: id } }, h("th", lab),
        cell(H.runs[1], on, f, key, unit, "on"), cell(H.runs[0], off, f, key, unit, "off")))));
    const ratioLine = isNum(ratio) ? h("p.hy-ratio", { dataset: { value: String(ratio) } }, tex(String.raw`\tau_{\mathrm{off}}/\tau_{\mathrm{on}}`), ` = ${fmt(ratio)} `,
      tagChip(widest([H.chain.geometry_tag, H.chain.F_bg_tag]), { size: "sm", title: "radiative chain: widest tag of the geometry and F_bg inputs" }),
      h("span.hy-cap", " from the structure chain (background channel only when OFF)")) : null;
    const none = !H.runs[1] && !H.runs[0];
    clear(pairHost).append(
      h("header.hy-head", h("h3.engrave", "Coupling ON vs OFF"),
        h("span.hy-state", { dataset: { state: st ? "on" : "off" } }, st ? "showing ON" : "showing OFF")),
      h("p.hy-off-def", richText(String.raw`OFF is a counterfactual: same dot, no guided-mode coupling ($g \to 0$); lifetime with only the background channel $F_{\mathrm{bg}}$.`)),
      ...[none ? h("p.hy-wait", "Press RUN: the shown state runs first, then the other state fills its column.") : table, none ? null : ratioLine,
        H.err ? h("p.hy-err", icon("warn", { size: 13 }), H.err) : null].filter(Boolean));
  }

  function rankRow(r, valueNode, sub, extra = null) {
    return h("li.hy-rank", { dataset: { id: r.id } },
      h("span.hy-r", String(r.rank)),
      h("div.hy-rb",
        h("div.hy-rl", h("span.hy-sym", tex(r.tex)), h("span.hy-what", r.what), valueNode),
        sub ? h("div.hy-sub", sub) : null,
        extra,
        h("div.hy-limit", h("b", "Limited by: "), richText(r.limit)),
        (r.good || r.poor) ? h("div.hy-range", { title: "class judgement, not sourced" },
          r.good ? h("span.hy-good", `good ${r.good}`) : null, r.poor ? h("span.hy-poor", `poor ${r.poor}`) : null,
          h("span.hy-cj", "class judgement, not sourced")) : null));
  }

  function renderNumbers() {
    const run = H.runs[1];
    const s = run?.scalars;
    const c = H.chain?.on;
    const cTag = H.chain ? H.chain.geometry_tag : null;
    const bTag = H.chain ? widest([H.chain.geometry_tag, H.chain.F_bg_tag]) : null;
    if (!s && !c) {
      clear(numHost).append(h("header.hy-head", h("h3.engrave", "Numbers to look at")),
        H.key && (H.runs[1] || H.runs[0]) ? skeleton("readouts", { lines: 4 }) : h("p.hy-wait", "Ten numbers, ranked: they fill after RUN."));
      return;
    }
    const items = [];
    const R = Object.fromEntries(RANKS.map((r) => [r.id, r]));
    const wait = pending();
    // 1 B on chip
    const rB = offChip() ? { ...R.B_chip, tex: bTex(), what: "B after the out-coupler: probability that a trigger puts a photon past the off-chip coupler" } : R.B_chip;
    items.push(rankRow(rB, s ? val(s.B_lens, "per pulse", tagOf(run, "B_lens")) : wait, s ? bSub(s) : null));
    // 2 HOM
    items.push(rankRow(R.hom, s ? h("span.hy-vs", val(s.hom_V_corr, "", tagOf(run, "hom_V_corr")), h("span.hy-k", "corrected"), val(s.hom_V_raw, "", tagOf(run, "hom_V_raw")), h("span.hy-k", "raw")) : pending()));
    // 3 g2
    items.push(rankRow(R.g2, s ? h("span.hy-vs", val(s.g2_0, "", tagOf(run, "g2_0")), h("span.hy-k", "intrinsic"), val(s.g2_raw, "", tagOf(run, "g2_raw")), h("span.hy-k", "raw")) : pending()));
    // 4 beta with its F_bg interval
    const rg = c?.beta_F_bg_range;
    const betaNode = c ? h("span.hy-vs.hy-beta", { dataset: { lo: String(rg?.beta_at_hi ?? ""), hi: String(rg?.beta_at_lo ?? "") } },
      val(c.beta, "", bTag), rg ? h("span.hy-int", `[${fmt(rg.beta_at_hi)}, ${fmt(rg.beta_at_lo)}]`) : null) : pending();
    items.push(rankRow(R.beta, betaNode, c ? richText(`interval over $F_{\\mathrm{bg}}$ ${fmt(rg?.F_bg_lo)}–${fmt(rg?.F_bg_hi)} (class range [E]; entered ${fmt(c.F_bg)}); forward $\\beta_R = f_{\\mathrm{dir}}\\beta$ = ${fmt(c.beta_R)}`) : null));
    // 5 eta_t (+ Landau-Zener validity)
    const tp = c?.taper;
    const lzBad = tp && tp.lz_valid === false;
    items.push(rankRow(R.eta_t, c ? h("span.hy-vs", val(c.eta_t, "", c.eta_t_mode === "computed" ? cTag : "E"),
      lzBad ? h("span.chip.hy-warn", { title: (tp.notes || []).join(" "), dataset: { lz: "invalid" } }, icon("warn", { size: 12 }), "Landau-Zener out of range: indicative only") : null) : pending(),
    c ? richText(c.eta_t_mode === "computed" ? `computed: supermode gap + Landau-Zener + tip overlap${tp && isNum(tp.kappa_L) ? `, $\\kappa L$ = ${fmt(tp.kappa_L)}` : ""}` : "entered efficiency (taper not computed)") : null));
    // 6 F_wg and the lifetime ratio
    const ratio = H.chain?.off?.tau_ratio_off_on;
    items.push(rankRow(R.F_wg, c ? h("span.hy-vs", val(c.F_wg, "", cTag), isNum(ratio) ? h("span.hy-k", richText(`$\\tau_{\\mathrm{off}}/\\tau_{\\mathrm{on}}$ ${fmt(ratio)}`)) : null) : pending(),
      c ? richText(`two-direction guided rate over $\\Gamma_0$; $F_{\\mathrm{bg}}$ ${fmt(c.F_bg)} entered`) : null));
    // 7 eta_prop
    items.push(rankRow(R.eta_prop, c ? val(c.eta_prop, "", cTag) : pending()));
    // 8 section
    items.push(rankRow(R.section, c ? h("span.hy-vs", h("span.hy-k", richText("$n_{\\mathrm{eff}}$")), val(c.n_eff, "", cTag), h("span.hy-k", richText("$n_{\\mathrm g}$")), val(c.n_g, "", cTag)) : pending(),
      c ? richText(`$\\Gamma_{\\mathrm{LN}}$ field fraction ${fmt(c.Gamma_LN_E2)}, electro-optic overlap ${fmt(c.Gamma_LN_EO)}; ${c.mode_count} guided chip mode${c.mode_count === 1 ? "" : "s"}; III-V section $n_{\\mathrm{eff}}$ ${fmt(c.n_eff_iiiv)}, $A_{\\mathrm{eff}}$ ${fmt(c.A_eff_um2)} µm²`) : null));
    // 9 V_pi L
    items.push(rankRow(R.vpil, c ? (isNum(c.V_pi_L_Vcm) ? h("span.hy-vs", h("span.hy-k", "≥"), val(c.V_pi_L_Vcm, "V cm", cTag), h("span.hy-k", "lower bound"))
      : h("span.hy-na", c.Gamma_LN_EO > 0 ? "not modelled for this cut and polarisation" : "no LN in the mode")) : pending(),
    c && isNum(c.V_pi_L_Vcm) ? "single arm, room temperature, uniform RF field over the LN" : null));
    // 10 detected rate
    items.push(rankRow(R.rate, s ? val(s.rate_detected_Hz, "counts/s", tagOf(run, "rate_detected_Hz")) : pending()));
    clear(numHost).append(
      h("header.hy-head", h("h3.engrave", "Numbers to look at"), h("span.hy-note", "coupling ON values")),
      h("p.hy-read", "Read 1 to 3 first. If 1 is low, 4, 5 and 7 show which stage; if 2 is low, it is the emitter and the temperature, not the waveguide."),
      h("ol.hy-ranks", items));
  }

  // ---------------------------------------------------------------- mode profiles
  function renderModes() {
    const m = H.modes;
    if (!m) {
      clear(modeHost).append(h("header.hy-head", h("h3.engrave", "Mode profiles")), h("p.hy-wait", H.runs[1] || H.runs[0] ? "Solving the two cross-sections (about a second per mode)" : "Run the device to solve its cross-sections"));
      return;
    }
    if (m.incompatible) { clear(modeHost).append(h("header.hy-head", h("h3.engrave", "Mode profiles")), h("p.hy-err", m.incompatible)); return; }
    const ann = (sec) => {
      const x = m.sections[sec];
      const parts = [h("span.mp-q", tex(String.raw`n_{\mathrm{eff}}`), " = ", h("span.mp-neff", { dataset: { value: String(x.n_eff) } }, x.n_eff.toFixed(4)))];
      if (isNum(x.n_g)) parts.push(h("span.mp-q", tex(String.raw`n_{\mathrm g}`), ` = ${x.n_g.toFixed(3)}`, sec === "beam" ? h("span.mp-k", " frozen-index") : null));
      if (sec === "beam" && isNum(x.A_eff_um2)) parts.push(h("span.mp-q", tex(String.raw`A_{\mathrm{eff}}`), ` = ${fmt(x.A_eff_um2)} µm²`));
      if (sec === "chip" && isNum(x.Gamma_LN_E2) && x.Gamma_LN_E2 > 0) {
        parts.push(h("span.mp-q", tex(String.raw`\Gamma_{\mathrm{LN}}^{E^2}`), ` = ${fmt(x.Gamma_LN_E2)}`));
        parts.push(h("span.mp-q", tex(String.raw`\Gamma_{\mathrm{LN}}^{\mathrm{EO}}`), ` = ${fmt(x.Gamma_LN_EO)}`));
      }
      parts.push(h("span.mp-q", `${x.mode_count} guided ${m.pol} mode${x.mode_count === 1 ? "" : "s"}`));
      return h("p.mp-ann", { dataset: { section: sec } }, ...parts, tagChip(m.tag, { size: "sm", title: "widest tag of the geometry inputs" }));
    };
    clear(modeHost).append(
      h("header.hy-head", h("h3.engrave", "Mode profiles"), h("span.hy-note", `λ = ${fmt(m.lambda_nm)} nm, grid ${fmt(m.res_nm)} nm`)),
      h("div.mp-pair", h("div.mp-cell", { dataset: { section: "beam" } }, charts.beam.el, ann("beam")), h("div.mp-cell", { dataset: { section: "chip" } }, charts.chip.el, ann("chip"))),
      h("p.mp-src", m.source + (m.hybridisation_warning ? `. ${m.hybridisation_warning}` : "")));
    for (const c of Object.values(charts)) { c.setTag(m.tag); c.render(); }
  }

  const MAT_NAME = (r) => ({ sin: "Si₃N₄", ln: "LiNbO₃", beam: String(r.material).split("@")[0], ox: "SiO₂", box: "SiO₂" }[r.name] || String(r.material));

  function buildMode(sec) {
    const x = H.modes?.sections?.[sec];
    if (!x) return null;
    const xs = x.x_nm.map((v) => v / 1000), ys = x.y_nm.map((v) => v / 1000);
    const shapes = x.outlines.filter((r) => r.name !== "box").map((r) => ({
      type: "rect", xref: "x", yref: "y", x0: r.x0 / 1000, x1: r.x1 / 1000, y0: r.y0 / 1000, y1: r.y1 / 1000,
      line: { color: "rgba(255,255,255,0.75)", width: 1 }, fillcolor: "rgba(0,0,0,0)" }));
    shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0, y1: 0, line: { color: "rgba(255,255,255,0.35)", width: 1, dash: "dot" } });
    const ann = x.outlines.filter((r) => r.name !== "box" && r.name !== "ox" && (r.x1 - r.x0) < 0.9 * (x.window_nm[1] - x.window_nm[0])).map((r) => ({
      x: (r.x1 / 1000), y: (r.y1 / 1000), xanchor: "left", yanchor: "bottom", text: MAT_NAME(r), showarrow: false, font: { size: 11, color: "#f2f2ee" } }));
    const layout = baseLayout({
      margin: { l: 46, r: 10, t: 10, b: 38 }, showlegend: false, hovermode: "closest",
      xaxis: { title: { text: "x (µm)" }, zeroline: false, ticks: "outside", constrain: "domain" },
      yaxis: { title: { text: "y (µm)" }, zeroline: false, ticks: "outside", scaleanchor: "x", scaleratio: 1, constrain: "domain" },
      shapes, annotations: ann,
    });
    return {
      data: [{ type: "heatmap", x: xs, y: ys, z: x.I, colorscale: "Viridis", zmin: 0, zmax: 1, showscale: false,
        hovertemplate: "x %{x:.3f} µm<br>y %{y:.3f} µm<br>|E|² %{z:.3f}<extra></extra>" }],
      layout,
    };
  }

  function modeTable(sec) {
    const x = H.modes?.sections?.[sec];
    if (!x) return null;
    const rows = [["effective index", x.n_eff], ["group index", x.n_g], ["mode area at the dot (µm²)", x.A_eff_um2], ["LN field fraction", x.Gamma_LN_E2], ["LN electro-optic overlap", x.Gamma_LN_EO], ["guided modes", x.mode_count]]
      .filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => ({ k, v: isNum(v) ? fmt(v, { sig: 5 }) : String(v), t: H.modes.tag }));
    return { columns: [{ key: "k", label: "quantity" }, { key: "v", label: "value" }, { key: "t", label: "tag" }], rows };
  }

  return {
    el, sync, afterRun, runOf, stages, render: () => { if (H.key) render(); },
    get chain() { return H.chain; }, get modes() { return H.modes; },
    dispose() { cancelJobs(); for (const c of Object.values(charts)) c.dispose(); },
  };
}
