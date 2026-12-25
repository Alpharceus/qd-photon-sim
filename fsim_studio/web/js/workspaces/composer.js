// Composer workspace: pick ANY material x structure x drive x setup from the registry and run it.
// Board (left 60%): viz3d viewport, the beam chain of mounts (Drive -> Dot -> Structure -> Setup),
// the temperature plate, parameter sheet, run bar. Shelf (right 40%): validity plaque, readouts,
// chart cards. No physics and no per-kind branching here: every kind, parameter, band, tag and
// status comes from GET /api/compose/registry; every number from /api/compose/*.
import { h, clear, svgEl, debounce, reducedMotion } from "../ui/dom.js";
import { icon } from "../ui/icons.js";
import { tagChip, normTag, widest } from "../ui/tagChip.js";
import { createReadout, paramLabelNode } from "../ui/readout.js";
import { exportButtons } from "../ui/exporter.js";
import { tex, symbolFor, symbolText, richPlain, richText, registryText } from "../ui/math.js";
import { segmented, toast, skeleton, emptyState, errorState, popover, closePopover } from "../ui/controls.js";
import { fmt, fmtSeconds, isNum } from "../ui/format.js";
import { displayUnit, displayNotation } from "../ui/units.js";
import { chartCard } from "../charts/chartCard.js";
import { baseLayout, colors as themeColors } from "../charts/theme.js";
import { renderParamForm, readLeaf } from "../ui/paramForm.js";
import { openChipPicker } from "../ui/chipPicker.js";
import { bandPanel } from "../ui/bandProfile.js";
import { pulseEndPanel } from "../ui/pulseEnd.js";
import { createHybrid, couplingOf, withCoupling, HYBRID_VIZ } from "./hybrid.js";

// Chain order and display names. The registry key is only a lookup into the payload.
const AXES = [
  { key: "drive", label: "Drive", reg: "drives" },
  { key: "material", label: "Dot", reg: "materials" },
  { key: "structure", label: "Structure", reg: "structures" },
  { key: "setup", label: "Setup", reg: "setups" },
];
const SCHEMA = "fsim-composed/1";
// Display limits of the temperature slider (the spec accepts the wider T_K band; the number box is free).
const T_SLIDER = [1, 300];
const TSWEEP_MAX = 31;
const SERIES_MAX = 200;
const T_SOURCE = "operating temperature set in the Composer";
// Readouts on the shelf: observable id, label, unit, which result field carries the number.
// `sym` is the display notation (sub/superscripts, never engraved caps); `label` is its plain-text twin.
const READOUTS = [
  { key: "g2_0", label: "g²(0)", tex: String.raw`g^{(2)}(0)`, unit: "", curve: "g2" },
  { key: "hom_I", label: "I_HOM", tex: String.raw`I_{\mathrm{HOM}}`, unit: "" },
  { key: "B_first_lens", label: "B, first lens", tex: String.raw`B_{\mathrm{lens}}`, unit: "" },
  { key: "rate_detected_Hz", label: "Detected rate", unit: "counts/s" },
  { key: "F_P_eff", label: "F_P L", tex: String.raw`F_{\mathrm P}L`, unit: "" },
  { key: "tau_ps", label: "τ", tex: String.raw`\tau`, unit: "ps" },
];
// Drives with their own clock cycle (solvers "oneway" and "onehole") store the photon in a closed cavity: their results
// show photons per cycle instead of F_P L and τ.
const OWN_CYCLE_SOLVERS = new Set(["oneway", "onehole"]);
const ALL_READOUTS = [...READOUTS, { key: "n_ph", label: "n_ph", tex: String.raw`n_{\mathrm{ph}}`, unit: "" }];
const OWN_CYCLE_READOUTS = ["g2_0", "hom_I", "n_ph", "B_first_lens", "rate_detected_Hz"].map((k) => ALL_READOUTS.find((r) => r.key === k));
/** The tiles of the shelf for the solver of the result shown (none yet: the usual six). */
const readoutsFor = (solver) => (OWN_CYCLE_SOLVERS.has(solver) ? OWN_CYCLE_READOUTS : READOUTS);
const DEFAULT_OBS = ["g2_0", "hom_I", "B_first_lens"];
const DEFAULT_EXAMPLE = "example-pillar-resonant";
// P1-10: the server's per-point estimate is calibrated by the last measured run (wall time / estimate, per run mode), kept per browser.
const ETA_KEY = "fsim-studio:compose-eta-k";
// P1-4: the three-step guide stays until the first successful run in this browser.
const RAN_KEY = "fsim-studio:compose-ran";
const TALL_MQ = "(min-width: 1101px) and (min-height: 1200px)";   // keep in step with the .hom-row rule in compose.css
const clone = (x) => JSON.parse(JSON.stringify(x));

let S = null;

function readEtaK() { try { const o = JSON.parse(localStorage.getItem(ETA_KEY) || "{}"); return o && typeof o === "object" ? o : {}; } catch { return {}; } }
function readRan() { try { return localStorage.getItem(RAN_KEY) === "1"; } catch { return false; } }
/** Measured wall time over the server estimate, from the last run of this mode (1 before any run). */
function etaFactor(mode) { const k = S?.etaK?.[mode]; return isNum(k) && k > 0 ? k : 1; }
function noteMeasured(mode, elapsed, est, cached) {
  if (cached || !(isNum(elapsed) && isNum(est) && est > 0)) return;
  const k = Math.min(20, Math.max(0.2, elapsed / est));
  S.etaK = { ...S.etaK, [mode]: k };
  try { localStorage.setItem(ETA_KEY, JSON.stringify(S.etaK)); } catch { /* private window */ }
}

// ---------------------------------------------------------------- lifecycle
export function mount(el, ctx) {
  S = {
    ctx, el, reg: null, spec: null, entries: {}, val: null, valSeq: 0, run: null, series: null,
    mode: "point", tGrid: { lo: T_SLIDER[0], hi: T_SLIDER[1], n: 13 }, ser: { path: null, lo: 0, hi: 1, n: 21, obs: [] },
    openAxis: null, forms: {}, charts: {}, readouts: {}, dom: {}, job: null, runState: "idle", timer: null,
    scene: null, sceneSeq: 0, card: null, edits: 0, lastError: null, disposers: [], tt0: 0,
    vmView: "device", runSpec: null, savedRun: null, etaK: readEtaK(), ran: readRan(), hy: null,
  };
  el.classList.add("ws-compose");
  S.disposers.push(ctx.state.on("theme", (m) => S?.scene?.setTheme?.(m)));
  // tall desktop window: the HOM chart leaves the right column and spans both columns, so neither column keeps an empty band
  if (window.matchMedia) {
    const mq = window.matchMedia(TALL_MQ);
    mq.addEventListener?.("change", placeHom);
    S.disposers.push(() => mq.removeEventListener?.("change", placeHom));
  }
  update(ctx.args);
}

export function unmount() {
  if (!S) return;
  closePopover();
  S.job?.cancel?.();
  clearInterval(S.timer);
  for (const d of S.disposers) d();
  for (const c of Object.values(S.charts)) c.dispose();
  try { S.scene?.dispose?.(); } catch { /* gone */ }
  S.ro?.disconnect();
  S.pe?.dispose();
  S.hy?.dispose();
  S.ctx.state.set({ run: null });
  S.el.classList.remove("ws-compose");
  S = null;
}

export async function update(args) {
  if (!S) return;
  const card = args?.[0] || null;
  if (S.dom.board && card === S.card) return;
  S.card = card;
  S.job?.cancel?.();
  renderSkeleton();
  try {
    S.reg = await S.ctx.api.composeRegistry();
    indexRegistry();
    try { S.examples = await S.ctx.api.getJSON("/api/compose/examples"); } catch { S.examples = S.examples || []; }
    const ex = card ? (S.examples || []).find((e) => e.name === card) : null;
    if (ex) {
      // #/compose/<example name>: a class example from cards/composed (the Start page quick starts link here)
      S.seed = null;
      S.spec = normaliseSpec(ex.design.composed);
      S.exampleName = ex.name;
      for (const a of AXES) if (!S.entries[a.key].get(S.spec[a.key].kind)) throw new Error(`example ${card}: unknown ${a.label} kind "${S.spec[a.key].kind}"`);
    } else if (card) {
      S.seed = null;
      const info = await S.ctx.api.getJSON(`/api/cards/${encodeURIComponent(card)}`);
      const composed = info?.design?.composed;
      if (!composed) throw new Error(`card ${card} carries no composed spec`);
      S.spec = normaliseSpec(composed);
      for (const a of AXES) if (!S.entries[a.key].get(S.spec[a.key].kind)) throw new Error(`card ${card}: unknown ${a.label} kind "${S.spec[a.key].kind}"`);
    } else if ((S.seed = takeSeed())) {
      S.spec = normaliseSpec(S.seed.design.composed);
      for (const a of AXES) if (!S.entries[a.key].get(S.spec[a.key].kind)) throw new Error(`paper design: unknown ${a.label} kind "${S.spec[a.key].kind}"`);
    } else {
      S.seed = null;
      S.spec = await startSpec();
    }
    if (!S || S.card !== card) return;
    S.run = null; S.series = null; S.edits = 0; S.lastError = null; S.openAxis = null;
    S.runSpec = null; S.savedRun = null; S.runState = "idle";
    S.ctx.state.set({ run: null });
    S.ser.path = null;
    await loadSavedRun();
    renderAll();
    if (S.runState === "saved") S.dom.runStatus.textContent = "Saved result loaded; RUN makes a fresh one";
    await revalidate();
    presetPulseEnd();
    loadScene();
  } catch (e) {
    if (!S) return;
    clear(S.el).append(h("div.ws-pad", errorState({
      title: card ? `Could not open ${card}` : "Could not open the Composer", message: e.message,
      actions: [{ label: "Retry", fn: () => { S.card = "\u0000"; update(args); } }],
    })));
  }
}

/** A card saved with its last run: show that run, marked as a saved result with its spec hash (R2 finish). Stale or missing: nothing. */
async function loadSavedRun() {
  if (!S.card) return;
  try {
    const r = await S.ctx.api.getJSON(`/api/compose/saved-run/${encodeURIComponent(S.card)}`);
    if (!S || !r?.run || !r.matches) return;
    S.run = r.run;
    S.runSpec = clone(S.spec);
    S.savedRun = { hash: r.spec_hash, at: r.saved_at, run: r.run };
    S.runState = "saved";
  } catch { /* a shipped card, or no stored run: nothing to show */ }
}

/** Papers -> "Open in Composer": state.composeSeed first, sessionStorage as fallback; taken once. */
function takeSeed() {
  let seed = S.ctx.state.get("composeSeed");
  if (!seed) { try { seed = JSON.parse(sessionStorage.getItem("fsim-studio:compose-seed") || "null"); } catch { seed = null; } }
  S.ctx.state.set({ composeSeed: null });
  try { sessionStorage.removeItem("fsim-studio:compose-seed"); } catch { /* private window */ }
  return seed?.design?.composed ? seed : null;
}

// ---------------------------------------------------------------- registry + spec
function indexRegistry() {
  for (const a of AXES) {
    const m = new Map();
    for (const e of S.reg[a.reg] || []) m.set(e.kind, e);
    S.entries[a.key] = m;
  }
}
const entry = (axis) => S.entries[axis].get(S.spec[axis].kind);
const axisOf = (key) => AXES.find((a) => a.key === key);

function tLeaf(v, tag = "A", source = T_SOURCE) { return { value: v, unit: "K", tag, source }; }

function normaliseSpec(raw) {
  const spec = { schema: SCHEMA, solver: raw.solver || "auto" };
  const t = raw.T_K;
  spec.T_K = t !== null && typeof t === "object" ? clone(t) : tLeaf(Number(t));
  for (const a of AXES) spec[a.key] = { kind: raw[a.key].kind, params: clone(raw[a.key].params || {}) };
  return spec;
}

function specWith(axis, kind) {
  const s = clone(S.spec);
  s[axis] = { kind, params: {} };
  return s;
}

/** Opening with no card or seed: the default example; the first-valid search when it is missing. */
async function startSpec() {
  try {
    S.examples = await S.ctx.api.getJSON("/api/compose/examples");
  } catch { S.examples = []; }
  const ex = (S.examples || []).find((e) => e.name === DEFAULT_EXAMPLE);
  if (ex) {
    const spec = normaliseSpec(ex.design.composed);
    if (AXES.every((a) => S.entries[a.key].get(spec[a.key].kind))) { S.exampleName = ex.name; return spec; }
  }
  S.exampleName = null;
  return defaultSpec();
}

/** Replace the working spec by a design from the examples row or a tier chip, then redraw. */
async function openDesign(design, name) {
  const spec = normaliseSpec(design.composed);
  for (const a of AXES) if (!S.entries[a.key].get(spec[a.key].kind)) { toast(`${name}: unknown ${a.label} kind "${spec[a.key].kind}"`, { kind: "error" }); return; }
  S.job?.cancel?.();
  S.spec = spec; S.exampleName = name; S.seed = null;
  S.run = null; S.series = null; S.edits = 0; S.lastError = null; S.openAxis = null; S.val = null;
  S.runSpec = null; S.savedRun = null; S.runState = "idle";
  S.ctx.state.set({ run: null });
  S.ser.path = null;
  renderAll();
  await revalidate();
  loadScene();
}

/** First ready entry per axis, then the first combination the validator accepts (greedy per axis). */
async function defaultSpec() {
  const ready = (a) => (S.reg[a.reg] || []).filter((e) => e.status === "ready");
  const spec = { schema: SCHEMA, solver: "auto", T_K: tLeaf(4.2) };
  for (const a of AXES) spec[a.key] = { kind: ready(a)[0].kind, params: {} };
  let res = await S.ctx.api.composeValidate(spec);
  for (let pass = 0; pass < 2 && !res.ok; pass++) {
    for (const a of AXES) {
      for (const e of ready(a)) {
        const t = clone(spec); t[a.key] = { kind: e.kind, params: {} };
        const r = await S.ctx.api.composeValidate(t);
        if (r.ok) { spec[a.key] = t[a.key]; res = r; break; }
      }
      if (res.ok) break;
    }
  }
  return spec;
}

// ---------------------------------------------------------------- validation
const scheduleValidate = debounce(() => { revalidate(); }, 250);

async function revalidate() {
  if (!S) return;
  const seq = ++S.valSeq;
  try {
    const v = await S.ctx.api.composeValidate(S.spec);
    if (!S || seq !== S.valSeq) return;
    S.val = v;
  } catch (e) {
    if (!S || seq !== S.valSeq) return;
    S.val = { ok: false, issues: [{ level: "error", path: "request", message: e.message }], resolved: {}, solver: null, eta_s: null };
  }
  renderMounts();
  renderPlaque();
  syncRunbar();
  syncPulseEnd();
  syncHybrid();
  drawBeam();
  sceneSoon();
}

// ---------------------------------------------------------------- hybrid waveguide (wg-ui-2)
/** The structure draws with the hybrid waveguide viewer: the coupling switch and the hybrid shelf panels apply. */
function hybridActive() { return !!S?.spec && entry("structure")?.viz === HYBRID_VIZ; }
function syncHybrid() { S?.hy?.sync(S.spec, hybridActive()); }

/** Coupling ON / OFF (mount switch and the 3D HUD): set the leaf, show the stored result of that state at once, re-run (cached).
 *  A view switch, not an edit of the card: it does not mark the card edited. */
async function setCoupling(on) {
  if (!S || !hybridActive() || couplingOf(S.spec) === (on ? 1 : 0)) return;
  S.spec = withCoupling(S.spec, on);
  renderMounts();
  S.hy?.render();
  const stored = S.hy?.runOf(on ? 1 : 0);
  if (stored) { S.run = stored; S.runSpec = clone(S.spec); S.ctx.state.set({ run: stored }); renderResults(); }
  await revalidate();
  loadScene();
  if (S && S.val?.ok && S.runState !== "running" && S.mode === "point") run();
}

/** The pulse-end panel belongs to pulsed coherent drives (the registry says which drive provides coherent_pulse). */
function syncPulseEnd() {
  if (!S?.pe) return;
  const d = (S.reg?.drives || []).find((x) => x.kind === S.spec?.drive?.kind);
  S.pe.sync(!!d && (d.provides || []).includes("coherent_pulse"));
}

/** Opened by "Open optimum in Composer": set the panel's switches the way the paper's optimum item states its solver. */
async function presetPulseEnd() {
  const seed = S?.seed;
  if (!seed?.paper || !seed.item) return;
  try {
    const known = await S.ctx.api.getJSON("/api/papers");                 // only a catalogued card is fetched (a hand-made seed names none)
    if (!Array.isArray(known) || !known.some((x) => x.id === seed.paper)) return;
    const paper = await S.ctx.api.getJSON(`/api/papers/${encodeURIComponent(seed.paper)}`);
    const rows = paper.reproduce || [];
    const e = rows.find((x) => x.item === seed.item);
    const src = e?.mode === "optimum" ? e : rows.find((x) => x.item === e?.of && x.mode === "optimum");
    const sv = src?.optimum?.solver;
    if (!S || !sv || S.seed !== seed) return;
    const on = (v) => !(v === false || v === "off");
    const solver = { phonons: on(sv.phonons), radiative: on(sv.radiative) };
    S.pe.preset(solver, `Switches preset from the paper's item: phonons ${solver.phonons ? "on" : "off"}, radiative decay ${solver.radiative ? "on" : "off"}.`);
  } catch { /* the switches stay at their defaults */ }
}

const sceneSoon = debounce(() => loadScene(), 500);

function issuesFor(axis) {
  return (S.val?.issues || []).filter((i) => String(i.path || "").startsWith(`${axis}.`) || i.path === `${axis}.kind` || i.path === axis);
}

/** The validator's reason when the (material, structure) pair is declared unbuildable (spec.py), else null. Such a chain is not a device. */
const INCOMPAT_RE = /^incompatible with the chosen material: /;
function incompatibility() {
  const hit = (S.val?.issues || []).find((i) => i.level === "error" && INCOMPAT_RE.test(String(i.message || "")));
  return hit ? String(hit.message).replace(INCOMPAT_RE, "") : null;
}

// ---------------------------------------------------------------- skeleton + layout
function renderSkeleton() {
  clear(S.el).append(h("div.composer.is-loading", { "aria-busy": "true" },
    h("section.board", h("div.board-head", skeleton("title", { lines: 2 })),
      h("div.board-table", h("div.sk-viewport", skeleton("block", { lines: 0 })),
        h("div.sk-chain", Array.from({ length: 4 }, () => skeleton("mount", { lines: 3 }))))),
    h("section.shelf", skeleton("plaque", { lines: 2 }), skeleton("readouts", { lines: 5 }), skeleton("chart", { lines: 0, height: 260 }))));
}

/** The HOM card sits in the shelf, or in the full-width row below both columns in a tall desktop window. */
function placeHom() {
  const hom = S?.charts?.hom?.el, row = S?.dom?.homRow;
  if (!hom || !row) return;
  const tall = !!window.matchMedia?.(TALL_MQ).matches;
  if (tall && hom.parentNode !== row) row.append(hom);
  else if (!tall && hom.parentNode === row) row.parentNode.querySelector(".shelf")?.insertBefore(hom, S.charts.series?.el || S.dom.notes);
}

function renderAll() {
  for (const c of Object.values(S.charts)) c.dispose();
  S.charts = {};
  try { S.scene?.dispose?.(); } catch { /* gone */ }
  S.scene = null;
  S.sceneKey = null;
  S.ro?.disconnect();
  S.pe?.dispose();
  S.dom = {};
  clear(S.el);
  const board = renderBoard();
  const shelf = renderShelf();
  S.dom.homRow = h("div.hom-row");
  S.el.append(h("div.composer", board, shelf, S.dom.homRow));
  S.dom.board = board;
  placeHom();
  S.ro = new ResizeObserver(() => drawBeam());
  S.ro.observe(S.dom.chain);
  renderMounts();
  renderPlaque();
  renderResults();
  syncRunbar();
  syncView();
  syncHybrid();
  requestAnimationFrame(drawBeam);
}

// ================================================================ BOARD
/** The "from paper" notice stays only while at least one swappable mount still holds the paper's kind (an axis with a single registry kind, the setup, cannot be swapped, so it does not count). */
function seedStillShown() {
  if (!S.seed) return false;
  const k = S.seed.design?.composed;
  return !k || AXES.some((a) => (S.reg[a.reg] || []).length > 1 && k[a.key]?.kind === S.spec[a.key].kind);
}

function renderBoard() {
  const head = h("header.board-head",
    h("div.bh-titles",
      h("div.bh-titleline",
        h("h1.board-title", S.card ? S.card.replace(/-design$/, "") : "Composer"),
        S.dom.dirty = h("span.chip.chip-dirty", { hidden: true, title: "Edits are local until you save them as a card" }, "edited")),
      h("p.ws-which", { title: "The Designer runs the fixed, validated platform cards (the top-bar roster); the Composer builds any combination from the registry." },
        h("b", "Composer"), " = any dot × structure × drive. For the validated platform cards use the ", h("a", { href: "#/design" }, "Designer"), "."),
      seedStillShown() ? h("p.seed-note.compose-seed", { dataset: { paper: S.seed.paper || "", item: S.seed.item || "" } }, icon("info", { size: 14 }), richText(`from paper ${S.seed.paper || ""}: ${S.seed.note || "ranged inputs collapsed to their central values"}${S.seed.collapsed?.length ? ` (${S.seed.collapsed.length} collapsed)` : ""}${S.seed.ladder ? ". This item's value comes from the four-level ladder solver; the Composer runs the two-level engine, so its readouts at this argmax differ from the item value." : ""}`)) : null,
      h("ol.board-desc.board-steps", { "aria-label": "How to compose a device", hidden: S.ran },
        h("li", h("b.bs-n", "1"), "Start from an example"),
        h("li", h("b.bs-n", "2"), "Click a mount's kind to swap it, its body to edit values"),
        h("li", h("b.bs-n", "3"), "RUN"))),
    h("div.bh-meta",
      h("div.bh-keys",
        S.dom.saveBtn = h("button.btn.btn-outline.bh-save", { type: "button", "aria-haspopup": "dialog", on: { click: (e) => saveAsPopover(e.currentTarget) } }, icon("download", { size: 16 }), "Save as composed card"))));

  // One "Start from:" row: Examples and Tiers are two menus (sentence-case names, not engraved caps).
  const tiers = S.reg.tiers || [];
  const exs = S.examples || [];
  const curEx = exs.find((e) => e.name === S.exampleName);
  const menuBtn = (cls, text, kind, title) => h(`button.btn.btn-outline.start-btn.${cls}`, {
    type: "button", "aria-haspopup": "menu", "aria-expanded": "false", title, dataset: { menu: kind, example: kind === "examples" ? (S.exampleName || "") : "" },
    on: { click: (e) => openStartMenu(e.currentTarget, kind) },
  }, h("span.start-btn-t", text), icon("chevronDown", { size: 14 }));
  const startRow = (exs.length || tiers.length) ? h("div.start-row", { role: "group", "aria-label": "Start from" },
    h("span.start-k", "Start from:"),
    exs.length ? menuBtn("start-examples", curEx ? `Example: ${curEx.label}` : "Examples", "examples", "Replace the chain by a worked example device") : null,
    tiers.length ? menuBtn("start-tiers", "Tiers", "tiers", "Tiers: literature device classes (preset chains). Replace the chain by one, or open its Designer card") : null) : null;

  S.dom.viewport = h("div.viewport-slot", { "aria-label": "Device model", role: "region" });
  S.dom.vmNote = h("span.vm-note", "");
  S.dom.vmId = h("span.id-chip.is-static.vm-id", { hidden: true, title: "Catalog ID of this device" }, h("span.id-k", "DEVICE"), S.dom.vmNote);
  S.dom.bandHost = h("div.band-host", { hidden: true, role: "region", "aria-label": "Material band view" });
  S.dom.vmViews = h("div.vm-views", { role: "group", "aria-label": "Viewport content" },
    ...[["device", "Device"], ["band", "Band"]].map(([v, label]) => h("button.vm-view", {
      type: "button", dataset: { view: v }, "aria-pressed": String(S.vmView === v),
      title: v === "band" ? "Band-edge and confinement profile of the chosen dot material" : "The 3D device model",
      on: { click: () => setView(v) },
    }, label)));
  const viewportMount = h("div.viewport-mount",
    h("div.vm-rail", h("span.engrave", "Device model"), S.dom.vmViews, S.dom.vmId),
    S.dom.viewport, S.dom.bandHost, h("span.post", { "aria-hidden": "true" }));

  S.dom.beamSvg = svgEl("svg", { class: "beam-svg", "aria-hidden": "true" });
  S.dom.mountHost = {};
  const cells = AXES.map((a) => (S.dom.mountHost[a.key] = h("div.mount-cell", { role: "listitem", dataset: { axis: a.key } })));
  S.dom.chain = h("div.chain", { role: "list", "aria-label": "Chain: drive to setup" }, S.dom.beamSvg, cells);
  S.dom.beamCap = h("p.beam-cap");

  S.dom.temp = renderTemp();
  S.dom.sheet = h("div.sheet-host");
  S.dom.runbar = renderRunbar();

  const table = h("div.board-table", viewportMount,
    h("div.chain-wrap", h("div.chain-scroll", S.dom.chain), S.dom.beamCap),
    S.dom.temp, S.dom.sheet);
  return h("section.board", { "aria-label": "Breadboard" }, head, startRow, table, S.dom.runbar);
}

/** The Examples / Tiers menu: a popover list (buttons keep the example-chip / tier-chip hooks). */
function openStartMenu(anchor, kind) {
  const close = () => { closePopover(); anchor.setAttribute("aria-expanded", "false"); };
  let items;
  if (kind === "examples") {
    items = (S.examples || []).map((ex) => h("button.start-item.example-chip", {
      type: "button", dataset: { example: ex.name }, "aria-pressed": String(S.exampleName === ex.name), title: ex.summary,
      on: { click: () => { close(); openDesign(ex.design, ex.name); } },
    }, h("span.si-name", ex.label), ex.summary ? h("span.si-sum", registryText(ex.summary)) : null));
  } else {
    items = (S.reg.tiers || []).map((t) => {
      const design = t.handoff === "design" && (t.cards || []).length;
      const here = t.handoff === "compose";
      const on = design || here;
      return h("button.start-item.tier-chip", {
        type: "button", dataset: { tier: t.id, handoff: t.handoff || "" }, disabled: !on,
        title: design ? `${t.summary} Opens ${t.cards[0]} in the Designer.`
          : here ? `${t.summary} Opens here as a composed spec.`
          : `${t.summary} This tier has no spec mapping, so it cannot open here.`,
        on: { click: async () => {
          close();
          if (design) { S.ctx.navigate(`#/design/${t.cards[0]}`); return; }
          if (!here) return;
          try {
            const d = await S.ctx.api.getJSON(`/api/compose/tier/${encodeURIComponent(t.id)}`);
            await openDesign(d.design, d.design.name);
          } catch (e) { toast(`Could not open ${t.label}: ${e.message}`, { kind: "error" }); }
        } },
      }, h("span.si-name", t.label, on ? null : h("span.si-off", "not mapped")),
      h("span.si-sum", design ? "Opens in the Designer" : here ? "Opens here" : registryText(t.summary || "")));
    });
  }
  const pop = popover(anchor, h("div.start-menu", { role: "group", "aria-label": kind === "examples" ? "Example devices" : "Tier presets" },
    h("h2.why-title", kind === "examples" ? "Example devices" : "Literature tiers"), h("div.start-list", items)), { label: kind === "examples" ? "Example devices" : "Tier presets", onClose: () => anchor.setAttribute("aria-expanded", "false") });
  pop.classList.add("start-pop");
  anchor.setAttribute("aria-expanded", "true");
  const w = Math.min(460, window.innerWidth - 24);
  pop.style.width = `${w}px`;
  const r = anchor.getBoundingClientRect();
  pop.style.left = `${Math.max(12, Math.min(r.left, window.innerWidth - w - 12))}px`;
  pop.style.maxHeight = `${Math.max(240, window.innerHeight - r.bottom - 24)}px`;
  queueMicrotask(() => (pop.querySelector('[aria-pressed="true"]') || pop.querySelector(".start-item:not(:disabled)"))?.focus());
}

// ---------------------------------------------------------------- material band view
function setView(v) {
  S.vmView = v;
  syncView();
}

/** Device (3D) or Band (the material's confinement profile): one viewport box, two contents. */
function syncView() {
  if (!S?.dom?.viewport) return;
  const band = S.vmView === "band";
  S.dom.viewport.hidden = band;
  S.dom.bandHost.hidden = !band;
  for (const b of S.dom.vmViews.querySelectorAll(".vm-view")) b.setAttribute("aria-pressed", String(b.dataset.view === S.vmView));
  if (band) renderBand();
  else requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));    // the 3D stage re-measures its slot
}

function renderBand() {
  if (!S?.dom?.bandHost || S.vmView !== "band") return;
  const e = entry("material");
  const params = S.spec.material.params;
  const get = (name) => { const p = e.params.find((q) => q.name === name); return p ? readLeaf(p, params[name]) : null; };
  const { el } = bandPanel(e, get);
  S.dom.bandHost.replaceChildren(el);
}

// ---------------------------------------------------------------- mounts
function leafText(p, raw) {
  const l = readLeaf(p, raw);
  const u = displayUnit(p.unit === "enum" ? "" : p.unit);
  if (l.kind === "range") return { text: `[${fmt(l.range[0])}, ${fmt(l.range[1])}]`, unit: u, tag: l.tag, ranged: true };
  const v = l.value;
  // eta tables ("NA:eta, NA:eta") read as "NA 0.7 → η 0.6"
  if (p.name === "eta_table" && typeof v === "string") {
    const pairs = v.split(",").map((s) => s.trim().split(":")).filter((q) => q.length === 2);
    if (pairs.length) return { text: pairs.map(([na, eta]) => `NA ${na} → η ${eta}`).join("; "), unit: "", tag: l.tag, ranged: false };
  }
  return { text: typeof v === "number" ? fmt(v) : typeof v === "boolean" ? (v ? "on" : "off") : String(v), unit: u, tag: l.tag, ranged: false };
}

/** One-line kind label for the mount: the registry label without its trailing parenthetical (the picker shows it whole). */
const shortKind = (label) => String(label).replace(/\s*\([^)]*\)\s*$/, "").trim() || String(label);

function renderMounts() {
  for (const a of AXES) {
    const host = S.dom.mountHost[a.key];
    const e = entry(a.key);
    const params = S.spec[a.key].params;
    // three summary rows: the fields you edited first, then the first main fields
    const mainAll = e.params.filter((p) => p.group !== "advanced");
    const edited = e.params.filter((p) => params[p.name] !== undefined);
    const shown = [...edited, ...mainAll.filter((p) => params[p.name] === undefined)].slice(0, 3);
    const tags = e.params.map((p) => readLeaf(p, params[p.name]).tag);
    const wide = widest(tags);
    const nEdit = edited.length;
    const bad = issuesFor(a.key).filter((i) => i.level === "error");
    const open = S.openAxis === a.key;
    const vals = h("div.mount-vals", shown.map((p) => {
      const t = leafText(p, params[p.name]);
      return h("div.mv", { class: params[p.name] !== undefined ? "is-edited" : "", title: `${symbolText(p)}: ${richPlain(p.help || "")}` },
        h("span.mv-k", paramLabelNode(p)),
        h("span.mv-line", h("span.mv-v", t.text), h("span.mv-u", t.unit), tagChip(t.tag, { size: "sm", title: p.source })));
    }));
    const mount = h("div.mount", { class: `${open ? "is-open" : ""} ${bad.length ? "has-issue" : ""}`, dataset: { axis: a.key, rim: wide || "" }, role: "group", "aria-label": `${a.label} mount: ${e.label}` },
      h("span.mount-head", h("span.engrave", a.label), wide ? tagChip(wide, { size: "sm", title: "widest tag of this mount's inputs" }) : null),
      h("span.mount-aperture", { "aria-hidden": "true" }),
      h("button.kind-chip", {
        type: "button", dataset: { axis: a.key, kind: e.kind }, "aria-haspopup": "dialog", title: `${e.label}. ${e.summary || ""} Click to swap the kind.`,
        "aria-label": `${a.label} kind: ${e.label}. Swap it`,
        on: { click: (ev) => openPicker(a, ev.currentTarget) },
      }, h("span.kc-label", registryText(shortKind(e.label))), icon("chevronDown", { size: 14 })),
      h("button.mount-body", {
        type: "button", dataset: { axis: a.key }, "aria-expanded": String(open),
        "aria-label": `Open the ${a.label} parameter sheet`,
        on: { click: () => toggleSheet(a.key) },
      }, vals,
      bad.length ? h("span.mount-issue", icon("warn", { size: 13 }), `${bad.length} issue${bad.length === 1 ? "" : "s"}`) : null,
      h("span.mount-foot", h("span.mf-edit", `${open ? "Close" : "Edit"} ${e.params.length} field${e.params.length === 1 ? "" : "s"}`, icon("chevronRight", { size: 13 })),
        nEdit ? h("span.mf-n", `${nEdit} edited`) : null)));
    if (a.key === "structure" && e.viz === HYBRID_VIZ && e.params.some((p) => p.name === "coupling")) {
      const st = couplingOf(S.spec);
      mount.querySelector(".mount-head").after(h("div.coupling-switch", { role: "group", "aria-label": "Waveguide coupling", dataset: { coupling: st ? "on" : "off" },
        title: "Coupling ON: the dot couples to the guided mode. OFF: counterfactual, same dot with no guided-mode coupling (g → 0); lifetime with only the background channel F_bg." },
      h("span.cs-k", "coupling"),
      ...[[1, "ON"], [0, "OFF"]].map(([v, t]) => h("button.cs-btn", { type: "button", dataset: { value: String(v) }, "aria-pressed": String(st === v), on: { click: (ev) => { ev.stopPropagation(); setCoupling(v === 1); } } }, t))));
    }
    host.replaceChildren(mount, h("span.post", { "aria-hidden": "true" }));
  }
  renderBand();
}

function toggleSheet(axis) {
  S.openAxis = S.openAxis === axis ? null : axis;
  renderMounts();
  renderSheet();
  requestAnimationFrame(drawBeam);
}

function renderSheet() {
  const host = S.dom.sheet;
  clear(host);
  if (!S.openAxis) { host.classList.remove("is-open"); return; }
  const a = axisOf(S.openAxis);
  const e = entry(a.key);
  const form = renderParamForm({
    axis: a.key, entry: e,
    getParams: () => S.spec[a.key].params,
    onEdit: (name, leaf) => editParam(a.key, name, leaf),
    onInspect: (info, o) => S.ctx.inspector.field(info, o),
  });
  S.forms[a.key] = form;
  host.classList.add("is-open");
  host.append(h("section.sheet", { "aria-label": `${a.label} parameters`, dataset: { axis: a.key } },
    h("header.sheet-head",
      h("div", h("h2.engrave.sheet-title", registryText(`${a.label}: ${e.label}`)),
        h("p.sheet-sub", `${e.params.length} fields from the registry. Edits apply to the next run; bands warn, they never clamp.`)),
      h("button.icon-btn", { type: "button", "aria-label": `Close ${a.label} sheet`, on: { click: () => toggleSheet(a.key) } }, icon("close", { size: 18 }))),
    e.refs?.length ? h("details.sheet-refs", h("summary", `${e.refs.length} reference${e.refs.length === 1 ? "" : "s"}`), h("ul", e.refs.map((r) => h("li", registryText(r))))) : null,
    form.el));
  if (!reducedMotion()) host.querySelector(".sheet").classList.add("mount-in");
  requestAnimationFrame(() => host.scrollIntoView({ block: "nearest", behavior: reducedMotion() ? "auto" : "smooth" }));
}

function markEdited() {
  S.edits += 1;
  if (S.dom.dirty) S.dom.dirty.hidden = false;
}

function editParam(axis, name, leaf) {
  const params = S.spec[axis].params;
  if (leaf === null) delete params[name]; else params[name] = leaf;
  markEdited();
  renderMounts();
  scheduleValidate();
  refreshSeriesPaths();
}

// ---------------------------------------------------------------- picker
/**
 * Reason a kind is declared incompatible with the chain as it stands, from registry_payload()["compat"], else null.
 * Entries are [axis, kind, axis2, kind2, reason] or {axis, kind, axis2, kind2, reason} or {material, structure, reason}.
 */
export function compatReason(compat, axis, kind) {
  for (const e of compat || []) {
    let ax, k, ax2, k2, reason;
    if (Array.isArray(e)) [ax, k, ax2, k2, reason] = e;
    else if (e && e.material !== undefined && e.structure !== undefined) { ax = "material"; k = e.material; ax2 = "structure"; k2 = e.structure; reason = e.reason; }
    else if (e) ({ axis: ax, kind: k, axis2: ax2, kind2: k2, reason } = e);
    if (!reason) continue;
    if ((ax === axis && k === kind && S.spec[ax2]?.kind === k2) || (ax2 === axis && k2 === kind && S.spec[ax]?.kind === k)) return reason;
  }
  return null;
}

function openPicker(a, anchor) {
  const entries = S.reg[a.reg] || [];
  const base = new Set((S.val?.issues || []).filter((i) => i.level === "error").map((i) => `${i.path}|${i.message}`));
  openChipPicker(anchor, {
    axisLabel: a.label, entries, current: S.spec[a.key].kind,
    check: async (kind) => {
      const hit = compatReason(S.reg.compat, a.key, kind);
      if (hit) return { ok: false, reason: hit };
      try {
        const r = await S.ctx.api.composeValidate(specWith(a.key, kind));
        const fresh = (r.issues || []).filter((i) => i.level === "error" && !base.has(`${i.path}|${i.message}`));
        return fresh.length ? { ok: false, reason: fresh.map((i) => i.message).join("; ") } : { ok: true };
      } catch (e) { return { ok: false, reason: e.message }; }
    },
    onPick: (kind) => {
      if (kind === S.spec[a.key].kind) return;
      S.spec[a.key] = { kind, params: {} };
      markEdited();
      // the swap drops the result the shelf was showing: a run still in flight belongs to the old chain, and the status line must
      // not keep saying "Result on shelf" over empty readouts (N2: a test that waited for 'done' then read the empty shelf)
      S.job?.cancel?.();
      S.job = null;
      S.run = null; S.series = null; S.lastError = null; S.savedRun = null; S.runSpec = null;
      S.ser.path = null;
      setRunState("idle");
      if (S.seed && !seedStillShown()) { S.seed = null; S.el.querySelector(".compose-seed")?.remove(); }
      renderMounts();
      if (S.openAxis === a.key) renderSheet();
      renderResults();
      syncRunbar();
      revalidate();
      requestAnimationFrame(() => S.dom.mountHost[a.key].querySelector(".kind-chip")?.focus());
    },
  });
}

// ---------------------------------------------------------------- beam
function beamAlpha() {
  const rate = S.run?.scalars?.rate_detected_Hz;
  if (!(isNum(rate) && rate > 0)) return { a: 0.45, text: S.run ? "Beam at rest level: no detected rate on this path" : "Beam at rest level until the first run" };
  const k = Math.max(0, Math.min(1, (Math.log10(rate) - 3) / 5));
  return { a: 0.45 + 0.55 * k, text: `Beam intensity follows log₁₀ detected rate: ${fmt(rate)} counts/s` };
}

function drawBeam() {
  if (!S?.dom?.chain) return;
  const svg = S.dom.beamSvg;
  const box = S.dom.chain.getBoundingClientRect();
  if (!box.width) return;
  svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  svg.setAttribute("width", box.width);
  svg.setAttribute("height", box.height);
  clear(svg);
  const at = (key) => {
    const m = S.dom.mountHost[key]?.querySelector(".mount");
    if (!m) return null;
    const r = m.getBoundingClientRect();
    const ap = m.querySelector(".mount-aperture")?.getBoundingClientRect();
    return { x: r.left - box.left + r.width / 2, y: ap ? ap.top - box.top + ap.height / 2 : r.top - box.top + r.height / 2, bottom: r.bottom - box.top, top: r.top - box.top };
  };
  const drive = at("drive"), dot = at("material"), str = at("structure"), last = at("setup");
  if (!drive || !dot || !str || !last) return;
  const y = dot.y;
  const { a, text } = beamAlpha();
  const running = S.runState === "running";
  // Phone: the chain is a 2x2 grid (drive, dot / structure, setup). The beam leaves the dot, runs down the
  // right gutter, back along the gap between the rows, and enters the second row from the left.
  const wrapped = Math.abs(str.y - dot.y) > 12;
  svg.append(svgEl("path", { d: `M ${drive.x} ${y} L ${dot.x} ${y}`, class: "lead" }));
  let d;
  let stop;
  if (wrapped) {
    const xr = box.width - 2, xl = 2, ym = (dot.bottom + str.top) / 2, y2 = str.y;
    d = `M ${dot.x} ${y} L ${xr} ${y} L ${xr} ${ym} L ${xl} ${ym} L ${xl} ${y2} L ${last.x} ${y2}`;
    stop = `M ${last.x} ${y2 - 9} L ${last.x} ${y2 + 9}`;
  } else {
    d = `M ${dot.x} ${y} L ${last.x} ${y}`;
    stop = `M ${last.x} ${y - 9} L ${last.x} ${y + 9}`;
  }
  svg.append(svgEl("path", { d, class: "beam-halo", style: `opacity:${(a * 0.4).toFixed(3)}` }));
  svg.append(svgEl("path", { d, class: `beam${running && !reducedMotion() ? " is-running" : ""}`, style: `opacity:${a.toFixed(3)}`, "data-alpha": a.toFixed(3), "stroke-linejoin": "round" }));
  svg.append(svgEl("circle", { cx: dot.x, cy: y, r: 7, class: "beam-src", style: `opacity:${a.toFixed(3)}` }));
  svg.append(svgEl("path", { d: stop, class: "beam-stop" }));
  S.dom.beamCap.textContent = text;
}

// ---------------------------------------------------------------- temperature plate
function renderTemp() {
  const leaf = () => S.spec.T_K;
  const tNow = () => Number(leaf().value ?? (Array.isArray(leaf().range) ? leaf().range[0] : 4.2));
  const valEl = h("input.fr-num.temp-num#temp-num", {
    type: "number", step: "any", value: String(Number(tNow().toPrecision(5))), "aria-label": "Temperature T_K in kelvin",
    on: { change: (e) => { const v = Number(e.target.value); if (Number.isFinite(v) && v > 0) setT(v); } },
  });
  const slider = h("input.hs-slider#temp-slider", {
    type: "range", min: T_SLIDER[0], max: T_SLIDER[1], step: 0.5, value: Math.min(T_SLIDER[1], Math.max(T_SLIDER[0], tNow())),
    "aria-label": "Temperature T_K, kelvin. Dragging revalidates",
    on: { input: (e) => { const v = Number(e.target.value); valEl.value = String(v); setT(v, true); } },
  });
  const sel = h("div.pf-tagsel", { role: "group", "aria-label": "Temperature provenance tag" });
  const syncSel = () => {
    clear(sel);
    for (const t of ["V", "DR", "E", "A"]) {
      const b = tagChip(t, { size: "sm", title: `set the tag of T_K to [${t}]`, onClick: () => { S.spec.T_K = { ...leaf(), tag: t }; markEdited(); syncSel(); scheduleValidate(); } });
      b.classList.toggle("is-on", t === normTag(leaf().tag));
      b.setAttribute("aria-pressed", String(t === normTag(leaf().tag)));
      sel.append(b);
    }
  };
  function setT(v) {
    S.spec.T_K = { ...leaf(), value: v, unit: "K" };
    delete S.spec.T_K.range;
    markEdited();
    slider.value = Math.min(T_SLIDER[1], Math.max(T_SLIDER[0], v));
    scheduleValidate();
  }
  syncSel();
  return h("div.heatsink.temp-plate", { role: "group", "aria-label": "Temperature plate" },
    h("div.hs-label", h("span.engrave", "Temperature"), h("span.temp-chip", tagChip(leaf().tag, { size: "sm", title: leaf().source }))),
    h("div.hs-control", h("span.hs-end", `${T_SLIDER[0]} K`), slider, h("span.hs-end", `${T_SLIDER[1]} K`)),
    h("div.hs-read", valEl, h("span.hs-unit", "K")),
    h("div.hs-keys", sel));
}

// ---------------------------------------------------------------- run bar
function renderRunbar() {
  S.seg = segmented({
    label: "Run mode", value: S.mode,
    options: [
      { value: "point", label: "Point", sub: "one T" },
      { value: "tsweep", label: "T sweep", sub: `n ≤ ${TSWEEP_MAX}` },
      { value: "series", label: "Series", sub: "any parameter" },
    ],
    onChange: (v) => { S.mode = v; if (v === "series") ensureSeriesPath(); syncRunbar(); },
  });
  const num = (key, obj, label, opts = {}) => h("label.rb-f", h("span.rb-fl", label),
    h("input.fr-num.rb-in", { type: "number", step: "any", value: String(obj[key]), "aria-label": label, dataset: { f: `${label}` },
      on: { change: (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) { obj[key] = opts.int ? Math.round(v) : v; clampGrid(); syncRunbar(); } } } }));
  S.dom.tsweepBox = h("div.rb-sub", { dataset: { for: "tsweep" } }, num("lo", S.tGrid, "T from (K)"), num("hi", S.tGrid, "T to (K)"), num("n", S.tGrid, "points", { int: true }));
  S.dom.seriesPath = h("select.fr-select.rb-path", { "aria-label": "Series x parameter", on: { change: (e) => { S.ser.path = e.target.value; seriesDefaults(); renderSeriesBox(); syncRunbar(); } } });
  S.dom.seriesBox = h("div.rb-sub.rb-series", { dataset: { for: "series" } });
  S.dom.eta = h("p.run-eta");
  S.dom.runBtn = h("button.run-key", { type: "button", on: { click: () => run() } }, icon("run", { size: 18 }), h("span", "RUN"));
  S.dom.cancelBtn = h("button.btn.btn-outline.cancel-btn", { type: "button", hidden: true, on: { click: cancelRun } }, icon("stop", { size: 16 }), "Cancel");
  S.dom.progress = h("div.progress", { role: "progressbar", "aria-label": "Run progress", "aria-valuemin": "0", "aria-valuemax": "100", hidden: true }, h("span.progress-fill"));
  S.dom.runStatus = h("p.run-status", { "aria-live": "polite" });
  return h("footer.runbar", { "aria-label": "Run controls" },
    h("div.rb-left", S.seg.el, S.dom.tsweepBox, S.dom.seriesBox, S.dom.eta),
    h("div.rb-right", h("div.rb-status", S.dom.progress, S.dom.runStatus), S.dom.cancelBtn, S.dom.runBtn));
}

function clampGrid() {
  S.tGrid.n = Math.max(1, Math.min(TSWEEP_MAX, S.tGrid.n));
  S.ser.n = Math.max(2, Math.min(SERIES_MAX, S.ser.n));
}

/** "drive.fwhm_ps" -> "Drive $\tau_{\mathrm{FWHM}}$": axis label plus the typeset symbol; the registry id is never shown. */
function pathRich(path) {
  if (path === "T_K") return "Temperature $T$";
  const [axis] = String(path).split(".");
  const p = paramSpecOf(path);
  const ax = AXES.find((a) => a.key === axis)?.label || axis;
  return `${ax} $${symbolFor(p || { name: String(path).split(".").pop() })}$`;
}

function paramSpecOf(path) {
  const [axis, name] = path.split(".");
  return entry(axis)?.params.find((p) => p.name === name) || null;
}

/** Sweepable numeric leaves of the current spec: T_K plus every numeric sweepable parameter that resolved. */
function sweepPaths() {
  const out = [{ path: "T_K", label: "Temperature T (K)" }];
  const resolved = S.val?.resolved || {};
  for (const a of AXES) {
    for (const p of entry(a.key).params) {
      const path = `${a.key}.${p.name}`;
      const r = resolved[path];
      if (p.sweepable && typeof p.default === "number" && r && typeof r.value === "number") out.push({ path, label: `${a.label}: ${symbolText(p)}${p.unit && p.unit !== "enum" && displayUnit(p.unit) ? ` (${displayUnit(p.unit)})` : ""}` });
    }
  }
  return out;
}

/** Observables the current drive VARIANT does not advertise (R2 F6): a cw incoherent pump has no per-pulse HOM or brightness. */
function hiddenObs() {
  const d = (S.reg.drives || []).find((x) => x.kind === S.spec?.drive?.kind);
  if (!d || !Array.isArray(d.observables_cw)) return new Set();
  const cwParam = (d.params || []).find((p) => p.name === "cw");
  const leaf = cwParam ? readLeaf(cwParam, S.spec.drive.params?.cw) : null;
  const cw = !!(leaf && leaf.value);
  return cw ? new Set(d.observables.filter((o) => !d.observables_cw.includes(o))) : new Set();
}

function ensureSeriesPath() {
  const hid = hiddenObs();
  if (hid.size) S.ser.obs = S.ser.obs.filter((q) => !hid.has(String(q).split(":")[0]));
  const list = sweepPaths();
  if (!list.some((x) => x.path === S.ser.path)) { S.ser.path = list[0]?.path || null; seriesDefaults(); }
  if (!S.ser.obs.length) S.ser.obs = (S.reg.observables || []).map((o) => o.id).filter((id) => DEFAULT_OBS.includes(id));
}

function seriesDefaults() {
  const path = S.ser.path;
  if (!path) return;
  if (path === "T_K") { S.ser.lo = 2; S.ser.hi = 100; S.ser.log = false; return; }
  const p = paramSpecOf(path);
  const cur = S.val?.resolved?.[path]?.value;
  if (p && isNum(p.lo) && isNum(p.hi)) { S.ser.lo = p.lo; S.ser.hi = p.hi; }
  else if (isNum(cur)) { S.ser.lo = cur * 0.5; S.ser.hi = cur * 1.5; }
  S.ser.log = !!p && p.scale === "log" && S.ser.lo > 0;
}

function refreshSeriesPaths() {
  if (!S?.dom?.seriesPath) return;
  ensureSeriesPath();
  renderSeriesBox();
}

function renderSeriesBox() {
  const list = sweepPaths();
  clear(S.dom.seriesPath);
  S.dom.seriesPath.append(...list.map((x) => h("option", { value: x.path, selected: x.path === S.ser.path }, x.label)));
  const inp = (key, label, int) => h("label.rb-f", h("span.rb-fl", label),
    h("input.fr-num.rb-in", { type: "number", step: "any", value: String(Number(Number(S.ser[key]).toPrecision(6))), "aria-label": label,
      on: { change: (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) { S.ser[key] = int ? Math.round(v) : v; clampGrid(); syncRunbar(); } } } }));
  const hid = hiddenObs();
  const obs = (S.reg.observables || []).filter((o) => !hid.has(o.id)).flatMap((o) => (o.conventions || ["intrinsic"]).map((c, _i, all) => ({ req: c === "intrinsic" ? o.id : `${o.id}:${c}`, label: `${o.label}${all.length > 1 ? ` (${c})` : ""}` })));
  const obsBox = h("details.rb-obs", h("summary.btn.btn-quiet", `Observables (${S.ser.obs.length})`),
    h("div.rb-obs-list", obs.map((o) => h("label.rb-check",
      h("input", { type: "checkbox", checked: S.ser.obs.includes(o.req), dataset: { obs: o.req },
        on: { change: (e) => { S.ser.obs = e.target.checked ? [...S.ser.obs, o.req] : S.ser.obs.filter((x) => x !== o.req); obsBox.querySelector("summary").textContent = `Observables (${S.ser.obs.length})`; syncRunbar(); } } }),
      h("span", o.label)))));
  S.dom.seriesBox.replaceChildren(h("label.rb-f", h("span.rb-fl", "x"), S.dom.seriesPath), inp("lo", "from"), inp("hi", "to"), inp("n", "points", true), obsBox);
}

function pointsFor() { return S.mode === "tsweep" ? S.tGrid.n : S.mode === "series" ? S.ser.n : 1; }

function syncRunbar() {
  if (!S?.dom?.runBtn) return;
  S.seg.select(S.mode);
  S.dom.tsweepBox.hidden = S.mode !== "tsweep";
  S.dom.seriesBox.hidden = S.mode !== "series";
  if (S.mode === "series") {
    ensureSeriesPath();
    const hidKey = [...hiddenObs()].sort().join(",");               // the advertised set changed (drive swap or cw switch): rebuild the list
    if (!S.dom.seriesBox.firstChild || hidKey !== S.hidKey) { S.hidKey = hidKey; renderSeriesBox(); }
  }
  const ok = !!S.val?.ok;
  const running = S.runState === "running";
  S.dom.runBtn.disabled = running || !ok || (S.mode === "series" && (!S.ser.obs.length || !S.ser.path));
  const inc = incompatibility();
  S.dom.runBtn.title = inc ? `INCOMPATIBLE: ${inc}` : !ok ? "The spec is not valid; the plaque lists why" : S.mode === "series" && !S.ser.obs.length ? "Choose at least one observable" : "";
  const eta = S.val?.eta_s;
  const n = pointsFor();
  renderHint();
  S.dom.eta.classList.toggle("is-incompatible", !!inc);
  S.dom.eta.title = inc ? `INCOMPATIBLE: ${inc}` : "";   // the run bar clamps the line to two rows; the tooltip and the plaque carry the full reason
  S.dom.runBtn.dataset.incompatible = inc ? "true" : "false";
  const per = isNum(eta) ? eta * etaFactor(S.mode) : null;
  const cal = isNum(S.etaK?.[S.mode]);
  S.dom.eta.textContent = !S.val ? "Validating"
    : inc ? `INCOMPATIBLE: ${inc}`
    : !ok ? "Not runnable until the issues on the plaque are resolved"
    : isNum(per) ? `${n} point${n === 1 ? "" : "s"}; estimated ${fmtSeconds(per * n)} (${fmtSeconds(per)} per point${cal ? ", calibrated by your last run" : ""})` : `${n} point${n === 1 ? "" : "s"}`;
}

// ---------------------------------------------------------------- run
function tGridBody() {
  const { lo, hi, n } = S.tGrid;
  return { lo, hi, n };
}

function seriesValues() {
  const { lo, hi, n, log } = S.ser;
  const out = [];
  for (let i = 0; i < n; i++) {
    const f = n === 1 ? 0 : i / (n - 1);
    out.push(log && lo > 0 && hi > 0 ? lo * Math.pow(hi / lo, f) : lo + (hi - lo) * f);
  }
  return out;
}

function run() {
  if (!S || !S.val?.ok) return;
  S.job?.cancel?.();
  clampGrid();
  S.lastError = null;
  const name = S.card || "composed";
  const spec = clone(S.spec);
  const n = pointsFor();
  const estRaw = (S.val.eta_s || 0) * n;
  const est = estRaw * etaFactor(S.mode);
  const xs = S.mode === "tsweep" ? tGridValues() : S.mode === "series" ? seriesValues() : null;
  setRunState("running", { eta: est, n, xs, xUnit: S.mode === "tsweep" || S.ser.path === "T_K" ? "K" : "", xName: S.mode === "tsweep" ? "T" : (S.mode === "series" ? richPlain(pathRich(S.ser.path)) : "") });
  const hooks = { onProgress: (k, n) => { if (S?.job === job) setProgress(k, n); } };
  let job;
  const mode = S.mode;
  if (mode === "series") {
    const values = seriesValues();
    job = S.ctx.api.composeSeries({ spec, path: S.ser.path, values, observables: S.ser.obs }, hooks);
  } else {
    job = S.ctx.api.composeRun(mode === "tsweep" ? { spec, mode, T_grid: tGridBody(), name } : { spec, mode, name }, hooks);
  }
  S.job = job;
  job.promise.then((r) => {
    if (!S || S.job !== job) return;
    S.job = null;
    // the coupling was switched while this run was in flight: its result is the OTHER state's. The pair keeps it; the
    // readouts show the current state's stored result, else the current state runs (a cache hit when it has run before).
    if (mode === "point" && hybridActive() && JSON.stringify(spec) !== JSON.stringify(S.spec)
      && JSON.stringify(withCoupling(spec, couplingOf(S.spec) === 1)) === JSON.stringify(S.spec)) {
      S.hy?.afterRun(spec, r.result);
      const stored = S.hy?.runOf(couplingOf(S.spec));
      if (!stored) {
        run();
        if (S && !S.job) { S.run = null; S.runSpec = null; setRunState("done", { elapsed: r.elapsed_s, cached: r.cached }); renderResults(); drawBeam(); }
        return;
      }
      S.run = stored; S.runSpec = clone(S.spec); S.savedRun = null; S.ctx.state.set({ run: stored });
      setRunState("done", { elapsed: r.elapsed_s, cached: true });
      renderResults({ fresh: true });
      drawBeam();
      return;
    }
    if (mode === "series") S.series = { ...r.result, spec_path: S.ser.path, obs: [...S.ser.obs] };
    else { S.run = r.result; S.runSpec = spec; S.savedRun = null; S.ctx.state.set({ run: r.result }); }
    if (mode === "point" && hybridActive() && JSON.stringify(spec) === JSON.stringify(S.spec)) S.hy?.afterRun(spec, r.result);
    noteMeasured(mode, r.elapsed_s, estRaw, r.cached);
    if (!S.ran) { S.ran = true; try { localStorage.setItem(RAN_KEY, "1"); } catch { /* private window */ } S.el.querySelector(".board-steps")?.setAttribute("hidden", ""); }
    setRunState("done", { elapsed: r.elapsed_s, cached: r.cached });
    renderResults({ fresh: true });
    drawBeam();
  }).catch((e) => {
    if (!S || S.job !== job) return;
    S.job = null;
    const b = e.body;
    const err = b?.error && typeof b.error === "object" ? b.error : { kind: b?.kind, message: b?.message || (typeof b?.error === "string" ? b.error : e.message) };
    if (err.kind === "cancelled") { setRunState("cancelled"); return; }
    S.lastError = { ...err, issues: b?.issues };
    setRunState("error");
    renderResults();
  });
}

function tGridValues() {
  const { lo, hi, n } = S.tGrid;
  return Array.from({ length: n }, (_, i) => (n === 1 ? lo : lo + ((hi - lo) * i) / (n - 1)));
}

function cancelRun() {
  S.job?.cancel();
  S.job = null;
  setRunState("cancelled");
}

function setProgress(k, n) {
  const pct = n ? Math.round((100 * k) / n) : 0;
  S.dom.runStatus.dataset.server = "1";
  S.dom.progress.hidden = false;
  S.dom.progress.classList.remove("is-indeterminate");
  S.dom.progress.firstChild.style.transform = `scaleX(${pct / 100})`;
  S.dom.progress.setAttribute("aria-valuenow", String(pct));
  const x = S.runInfo?.xs?.[Math.max(0, k - 1)];
  S.dom.runStatus.textContent = `Point ${k} of ${n}${isNum(x) ? `, ${S.runInfo.xName ? `${S.runInfo.xName} ` : ""}${fmt(x)}${S.runInfo.xUnit ? ` ${S.runInfo.xUnit}` : ""}` : ""}`;
}

function setRunState(st, info = {}) {
  S.runState = st;
  if (st === "running") S.runInfo = info;
  const running = st === "running";
  S.dom.cancelBtn.hidden = !running;
  S.dom.progress.hidden = !running;
  clearInterval(S.timer);
  if (running) {
    S.tt0 = performance.now();
    S.dom.progress.classList.add("is-indeterminate");
    S.dom.progress.firstChild.style.transform = "";
    S.dom.progress.removeAttribute("aria-valuenow");
    const tick = () => {
      if (!S) return;
      const el = (performance.now() - S.tt0) / 1000;
      if (!S.dom.runStatus.dataset.server) {
        // no per-point events from the server: the point under way is estimated from the calibrated per-point time (said so)
        const n = info.n || 1;
        const k = n > 1 && info.eta > 0 ? Math.min(n, Math.floor((el / info.eta) * n) + 1) : 0;
        const x = k ? info.xs?.[k - 1] : null;
        const at = k ? `; point ≈${k} of ${n}${isNum(x) ? ` (${info.xName ? `${info.xName} ` : ""}≈${fmt(x)}${info.xUnit ? ` ${info.xUnit}` : ""})` : ""}, estimated` : "";
        S.dom.runStatus.textContent = info.eta > 0 ? `Running, ${fmtSeconds(el)} of about ${fmtSeconds(info.eta)}${at}` : `Running, ${fmtSeconds(el)}`;
        const f = !(info.eta > 0) ? 0.5 : el > info.eta ? 0.9 + 0.09 * (1 - Math.exp(-(el - info.eta) / info.eta)) : 0.9 * el / info.eta;
        S.dom.progress.firstChild.style.transform = `scaleX(${f})`;
      }
    };
    S.dom.runStatus.textContent = "Submitting";
    delete S.dom.runStatus.dataset.server;
    tick();
    S.timer = setInterval(tick, 250);
  } else if (st === "idle") {
    S.dom.runStatus.textContent = "";
  } else if (st === "done") {
    S.dom.runStatus.textContent = info.cached ? `Done from cache in ${fmtSeconds(info.elapsed)}` : `Done in ${fmtSeconds(info.elapsed)}`;
  } else if (st === "cancelled") {
    S.dom.runStatus.textContent = "Cancelled; the last finished result stays on the shelf";
  } else if (st === "error") {
    S.dom.runStatus.textContent = "Run failed; see the shelf";
  }
  renderStatus();
  syncRunbar();
  drawBeam();
  syncStale();
  syncEmission();
}

/** P1-10: while a run is under way the shelf's numbers are the previous result: dimmed and tagged. */
function syncStale() {
  if (!S?.dom?.readouts) return;
  const stale = S.runState === "running" && !!(S.run || S.series);
  S.dom.readouts.classList.toggle("is-stale", stale);
  S.el.querySelector(".shelf")?.classList.toggle("is-running", S.runState === "running");
  if (S.dom.prevTag) S.dom.prevTag.hidden = !stale;
}

/**
 * P1-9: the 3D scene's emission animator. RUN plays generic pulses as progress feedback; a result plays the run's own numbers:
 * beta (else the first-lens efficiency) as the in-mode share, tau_ps as the glow decay (none for a drive with its own cycle), the drive's f_rep
 * for the pulse spacing.
 */
function syncEmission() {
  const sc = S?.scene;
  if (!sc?.setEmission) return;
  if (S.runState === "running") { sc.setEmission({ state: "running" }); return; }
  const s = S.run?.scalars;
  const useBeta = isNum(s?.beta);
  const v = useBeta ? s.beta : s?.B_first_lens;
  if (!s || !isNum(v)) { sc.setEmission({ state: "idle" }); return; }
  const hy = hybridActive();
  sc.setEmission({
    state: "result", beta: v, betaSym: useBeta ? "β" : "η",
    betaWhat: hy ? "into the beam mode" : useBeta ? "into the mode" : "collected at the first lens", betaShort: hy ? "into the beam mode" : useBeta ? "into the mode" : "collected",
    tau_ps: OWN_CYCLE_SOLVERS.has(s.solver) ? null : s.tau_ps, f_rep_MHz: S.sceneSpec?.drive?.pulse?.f_rep_MHz,
    stages: hy && v > 0 ? S.hy?.stages() : null,
  });
}

// ================================================================ SHELF
function renderShelf() {
  S.dom.plaqueHost = h("div.plaque-host");
  S.dom.status = h("div.shelf-status");
  S.dom.alert = h("div.shelf-alert");
  S.dom.hint = h("p.shelf-hint", { hidden: true });
  S.dom.labels = h("div.shelf-labels");
  S.dom.legend = tagLegend();
  S.dom.prevTag = h("p.prev-tag", { hidden: true, role: "status" }, icon("info", { size: 13 }), "Previous result: the numbers below belong to the last finished run");
  S.dom.trendNote = h("p.trend-note", { hidden: true, role: "note" });
  // beta: one line under the six tiles (the 3D emission counter reads this number)
  S.dom.betaLine = h("p.beta-line", { hidden: true, title: "Share of the dot's emission that enters the cavity or guided mode; the 3D view sends this share of its photons along the mode." });
  S.dom.sampler = h("section.sampler-box", { hidden: true, "aria-label": "Boson sampler test" });
  S.readouts = {};
  for (const r of ALL_READOUTS) S.readouts[r.key] = createReadout({ key: r.key, label: r.tex ? tex(r.tex) : r.label, labelText: r.label, onInspect: inspectKpi });
  S.dom.readouts = h("div.readouts", { role: "group", "aria-label": "Key readouts" }, READOUTS.map((r) => S.readouts[r.key].el));
  S.charts.series = chartCard({
    title: "Series", height: 280,
    build: () => buildSeries(), table: () => seriesTable(), filename: () => `${S?.run?.run_id || "fsim"}-series`,
  });
  S.charts.series.el.dataset.chart = "series";
  S.charts.tcurve = chartCard({
    title: "Against temperature", height: 280,
    build: () => buildTCurve(), table: () => tCurveTable(), filename: () => `${S?.run?.run_id || "fsim"}-T`,
  });
  S.charts.tcurve.el.dataset.chart = "tcurve";
  S.charts.hom = chartCard({
    title: "HOM visibility against photon separation", height: 240,
    build: () => buildHom(), table: () => homTable(), filename: () => `${S?.run?.run_id || "fsim"}-hom-dt`,
  });
  S.charts.hom.el.dataset.chart = "hom";
  S.pe = pulseEndPanel({ api: S.ctx.api, getSpec: () => S.spec });
  S.hy?.dispose();
  S.hy = createHybrid({ api: S.ctx.api, name: () => S.card || "composed", onPair: () => syncEmission(), current: () => S?.spec });
  S.dom.notes = h("details.drawer.notes-drawer", h("summary", h("span.engrave", "Model notes"), h("span.drawer-count")), h("div.drawer-body"));
  return h("section.shelf", { "aria-label": "Instrument shelf" },
    S.dom.plaqueHost,
    h("div.shelf-bar", S.dom.status, (S.exporter = exportButtons(exportArgs)).el),
    S.dom.alert, S.dom.hint, S.dom.labels, S.dom.legend, S.dom.prevTag, S.dom.readouts, S.dom.betaLine, S.dom.sampler, S.hy.el, S.pe.el,
    S.charts.hom.el, S.charts.series.el, S.charts.tcurve.el, S.dom.trendNote, S.dom.notes);
}

/** What the Export buttons download: the series when the Series mode has one, else the run (point or T sweep). */
function exportArgs() {
  const r = S?.run, sr = S?.series;
  const useSeries = !!sr && (S.mode === "series" || !r);
  if (!useSeries && !r) return null;
  const spec = clone(S.spec);
  if (useSeries) {
    const ser = sr.series || {};
    const reqs = Object.keys(ser.y || {});
    const columns = [{ key: "x", label: ser.path || sr.spec_path }];
    reqs.forEach((q, i) => { columns.push({ key: `y${i}`, label: q }, { key: `t${i}`, label: `${q} tag` }); });
    const rows = (ser.x || []).map((x, j) => Object.fromEntries([["x", x], ...reqs.flatMap((q, i) => [[`y${i}`, ser.y[q][j]], [`t${i}`, ser.tag?.[q] ?? ""]])]));
    return { kind: "composer-series", name: `${S.card || "composed"}-series`, spec, payload: { series: sr, request: { path: sr.spec_path, observables: sr.obs } }, table: { columns, rows } };
  }
  const prov = r.provenance || {};
  const tagOf = (k) => prov[k]?.tag ?? r.tag_chain ?? "";
  const T = r.curves?.T_hs;
  let table;
  if (Array.isArray(T) && T.length > 1) {
    const keys = Object.keys(r.curves).filter((k) => k !== "T_hs" && Array.isArray(r.curves[k]) && r.curves[k].length === T.length);
    const columns = [{ key: "T_K", label: "T_K" }, ...keys.flatMap((k) => [{ key: k, label: k }, { key: `${k}__tag`, label: `${k} tag` }])];
    const rows = T.map((t, j) => Object.fromEntries([["T_K", t], ...keys.flatMap((k) => [[k, r.curves[k][j]], [`${k}__tag`, tagOf(k === "g2" ? "g2_0" : k)]])]));
    table = { columns, rows };
  } else {
    const sc = r.scalars || {};
    const keys = Object.keys(sc).filter((k) => typeof sc[k] === "number" || typeof sc[k] === "string");
    table = { columns: [{ key: "key", label: "scalar" }, { key: "value", label: "value" }, { key: "tag", label: "tag" }], rows: keys.map((k) => ({ key: k, value: sc[k], tag: prov[k]?.tag ?? "" })) };
  }
  return { kind: Array.isArray(T) && T.length > 1 ? "composer-tsweep" : "composer-point", name: r.run_id || `${S.card || "composed"}-run`, spec, payload: { run_id: r.run_id, mode: r.mode, tag_chain: r.tag_chain, scalars: r.scalars, provenance: prov, curves: r.curves, T_grid: r.T_grid, labels: r.labels }, table };
}

function inspectKpi(key, last) {
  const s = S.run?.scalars || {};
  const spec = ALL_READOUTS.find((r) => r.key === key);
  const prov = S.run?.provenance?.[key];
  S.ctx.inspector.number({
    label: spec?.label || key, key,
    valueText: last && isNum(last.value) ? `${fmt(last.value)}${spec?.unit ? ` ${spec.unit}` : ""}` : "n/a",
    tag: last?.tag,
    notes: (prov?.inputs || []).slice(0, 40).map((p) => {
      const r = S.val?.resolved?.[p];
      return { key: h("span", pathRich(p)), tag: r?.tag, note: r ? `${r.value ?? JSON.stringify(r.range ?? r.choice)}${r.unit && displayUnit(r.unit) ? ` ${displayUnit(r.unit)}` : ""}` : "" };
    }).filter((n) => n.tag),
    source: s.solver ? `Composer engine, ${s.solver} solver` : "Composer engine",
  });
}

/** P1-5: the provenance tags explained where they appear (one line under the shelf head). */
function tagLegend() {
  const it = (t, word) => h("span.tl-item", tagChip(t, { size: "sm" }), word);
  return h("p.tag-legend", { title: "Every number carries one of these provenance tags. A result takes the widest tag among its inputs (A wider than E, wider than DR, wider than V)." },
    it("V", "verified"), it("DR", "derived"), it("E", "estimate"), it("A", "assumption"), h("span.tl-rule", "the widest input tag wins"));
}

// ---------------------------------------------------------------- plaque
// Before a run the validity is a status LINE (outline, icon + word); a filled plaque is a result.
function renderPlaque() {
  if (!S?.dom?.plaqueHost) return;
  const v = S.val;
  const run = S.run?.scalars;
  if (!v) { clear(S.dom.plaqueHost).append(h("section.plaque.plaque-none.plaque-line", h("div.plaque-word", icon("minus", { size: 18 }), h("span", "VALIDATING")))); return; }
  const ok = v.ok;
  const errs = (v.issues || []).filter((i) => i.level === "error");
  const warns = (v.issues || []).filter((i) => i.level !== "error");
  const runInvalid = run && run.valid === false;
  const status = ok && !runInvalid ? "pass" : "fail";
  const solver = run?.solver || v.solver;
  const regime = run?.regime || (v.regime && v.regime !== "unknown" ? v.regime : null);
  const reasons = [...errs.map((i) => ({ k: i.path, t: i.message, lvl: "error" })), ...(runInvalid ? (run.invalid_reasons || []).map((r) => ({ k: "run", t: r, lvl: "error" })) : []), ...warns.map((i) => ({ k: i.path, t: i.message, lvl: "warn" }))];
  const notes = (run?.notes || []).filter((n) => /phonon|polaron|Z\^2|Z²/i.test(n));
  const result = !!run;
  const inc = !ok ? incompatibility() : null;
  const word = inc ? "INCOMPATIBLE" : result ? (status === "pass" ? "VALID RESULT" : "INVALID RESULT") : (status === "pass" ? "VALID" : "INVALID");
  clear(S.dom.plaqueHost).append(h("section.plaque", { class: `plaque-${status}${result ? "" : " plaque-line"}`, "aria-label": "Validity", dataset: { status, ok: String(ok), kind: result ? "result" : "check", incompatible: inc ? "true" : "false" } },
    h("div.plaque-top",
      h("div.plaque-word", icon(status === "pass" ? "check" : "cross", { size: 18 }), h("span", word)),
      h("div.plaque-denom", { title: "Solver: the numerical engine that evaluates this chain (chosen from the regime and the drive)." }, h("span.k", "solver"), h("span.v", solver || "none"))),
    h("div.plaque-reasons",
      h("span.plaque-kv", { title: "Regime: weak or strong dot-cavity coupling, as the solver classifies it. It decides which solver runs." }, h("span.k", "regime"), h("span.v", regime || "known after a run")),
      isNum(v.eta_s) ? h("span.plaque-kv", h("span.k", "estimate"), h("span.v", fmtSeconds(v.eta_s))) : null),
    reasons.length ? h("ul.plaque-issues", reasons.slice(0, 8).map((r) => h("li", { class: r.lvl }, icon(r.lvl === "error" ? "cross" : "warn", { size: 13 }), h("span.pi-k", r.k), h("span.pi-t", richText(displayNotation(r.t)))))) : null,
    notes.length ? h("ul.plaque-issues.pi-notes", notes.slice(0, 2).map((n) => h("li", icon("info", { size: 13 }), h("span.pi-t", richText(displayNotation(n)))))) : null,
    h("p.plaque-source", ok ? "Checked: every mount is valid and the dot and structure fit together" : inc ? "Not a device: change the dot or the structure; RUN stays disabled until the pair fits" : "Fix the listed fields or change the kind; RUN stays disabled until this is valid")));
}

/** The empty shelf says what fills it: RUN, and how long it takes. */
function renderHint() {
  if (!S?.dom?.hint) return;
  const eta = S.val?.eta_s;
  const empty = !S.run && !S.series && S.runState !== "running";
  S.dom.hint.hidden = !empty;
  if (!empty) return;
  const n = pointsFor();
  S.dom.hint.replaceChildren(icon("run", { size: 13 }), isNum(eta) && S.val?.ok ? `Press RUN to fill these (about ${fmtSeconds(eta * n)})` : "Press RUN to fill these once the chain is valid");
}

function renderStatus() {
  if (!S?.dom?.status) return;
  const r = S.run;
  // "Result on shelf" only when a result is on the shelf: after a Save, a card swap or a spec change the heading reads Ready
  const saved = !!(S.savedRun && r && r === S.savedRun.run);
  const st = (S.runState === "done" || S.runState === "saved") && !r && !S.series ? "idle" : S.runState === "saved" && !saved ? "done" : S.runState;
  const word = { idle: "Ready", running: "Running", done: "Result on shelf", saved: "Saved result", error: "Run failed", cancelled: "Cancelled" }[st] || st;
  const ico = { idle: "minus", running: "retry", done: "check", saved: "check", error: "warn", cancelled: "stop" }[st] || "minus";
  // Node.append() stringifies null ("nullnull"): pass only real nodes.
  clear(S.dom.status).append(...[
    h("span.status-word", { dataset: { state: st } }, icon(ico, { size: 16 }), word),
    saved ? h("span.id-chip.is-static.saved-hash", { title: `The stored result of this design${S.savedRun.at ? `, saved ${S.savedRun.at}` : ""}; it is shown only while the design still hashes to it` }, h("span.id-k", "SPEC"), h("span.id-v", S.savedRun.hash)) : null,
    r ? h("span.status-mode", r.mode === "tsweep" || (r.T_grid || []).length > 1 ? `T sweep, ${r.T_grid.length} points` : "point run") : null,
    r?.run_id ? h("span.id-chip.is-static", h("span.id-k", "RUN"), h("span.id-v", r.run_id)) : null].filter(Boolean));
}

// ---------------------------------------------------------------- results -> shelf
// The server's verdict on the source for the group's boson sampler (result.sampler_check); hidden when a run has none.
const SAMPLER_COLS = [
  { key: "photons", name: "photons per cycle", head: () => "Photons per cycle", op: "≥", needs: "needs" },
  { key: "overlap", name: "overlap", head: () => "Overlap", op: "≥", needs: "needs" },
  { key: "g2", name: () => tex(String.raw`g^{(2)}(0)`), head: () => tex(String.raw`g^{(2)}(0)`), op: "≤", needs: "needs at most" },
];
/** The value with as many digits as it takes to differ from the limit it misses. */
const missedText = (v, limit) => [3, 4, 5, 6, 8].map((sig) => fmt(v, { sig })).find((t) => t !== fmt(limit)) || fmt(v);
function renderSampler(chk) {
  const box = S.dom.sampler;
  box.hidden = !chk;
  clear(box);
  if (!chk) return;
  box.dataset.level = String(chk.level);
  box.dataset.goal = String(chk.passes_goal);
  const goal = chk.rows.find((row) => row.n === chk.goal);
  const short = SAMPLER_COLS.filter((c) => !goal[c.key].ok).map((c, i) => {
    const { value, limit } = goal[c.key];
    return [i ? "; " : "", typeof c.name === "function" ? c.name() : c.name, ` ${isNum(value) ? missedText(value, limit) : "not available"}, ${c.needs} ${fmt(limit)}`];
  });
  box.append(
    h("p.sb-head", icon(chk.passes_goal ? "check" : "cross", { size: 16 }),
      h("span", "Boson sampler test: ", chk.passes_goal ? `good enough for ${chk.goal} photons${chk.level > chk.goal ? `, and for ${chk.level} with detectors that give few false clicks` : ""}` : ["not yet, ", short])),
    h("div.table-wrap", h("table.data-table",
      h("thead", h("tr", h("th", "Photons at once"), SAMPLER_COLS.map((c) => h("th", c.head())))),
      h("tbody", chk.rows.map((row) => h("tr", { dataset: { n: String(row.n) } }, h("th", { scope: "row" }, String(row.n)),
        SAMPLER_COLS.map((c) => h("td", { class: row[c.key].ok ? "sb-pass" : "sb-fail" }, `${c.op} ${fmt(row[c.key].limit)} `,
          h("span.sb-word", row[c.key].ok ? "pass" : "fail"))))))),
    ),
    h("p.sb-cap", "Calculated limits for an 8-channel chip fed by one dot. Detector false counts are not included."),
    ...(chk.gate === "ideal" ? [h("p.sb-cap", "This result assumes a perfect gate. A real gate gives fewer photons and a higher g2.")] : []));
}

function renderResults() {
  if (!S?.dom?.readouts) return;
  renderStatus();
  const r = S.run;
  clear(S.dom.alert);
  if (S.lastError) {
    const issues = S.lastError.issues;
    S.dom.alert.append(errorState({
      title: "The run failed", message: [S.lastError.message, S.lastError.suggestion].filter(Boolean).join(" ") + (issues ? ` ${issues.map((i) => i.message).join("; ")}` : ""),
      actions: [{ label: "Run again", primary: true, fn: () => run() }],
    }));
  }
  renderPlaque();
  renderHint();
  syncPulseEnd();
  clear(S.dom.labels);
  const s = r?.scalars || {};
  const labels = r?.labels || [];
  if (labels.length) S.dom.labels.append(...labels.map((l) => h("span.label-chip", l)));
  const mid = labels.some((l) => /midpoint/i.test(l));
  const shown = readoutsFor(s.solver);
  const tiles = shown.map((ro) => S.readouts[ro.key].el);
  if (tiles.length !== S.dom.readouts.children.length || tiles.some((t, i) => S.dom.readouts.children[i] !== t)) S.dom.readouts.replaceChildren(...tiles);
  for (const ro of shown) {
    const R = S.readouts[ro.key];
    if (!r) { R.update(null); continue; }
    const v = s[ro.key];
    const prov = r.provenance?.[ro.key];
    const tag = normTag(prov?.tag) || normTag(r.tag_chain);
    const cap = captionFor(ro.key, s);
    R.update({
      value: v, unit: ro.unit, tag, tagNote: prov?.inputs ? `${prov.inputs.length} inputs` : null,
      qualifier: mid ? "range midpoint" : "", caption: cap.line, why: cap.why, markChange: true,
      reason: s[`${ro.key}_invalid_reason`] || (s.invalid_reasons || [])[0] || `${ro.label} not computed for this spec`,   // the observable's own stated reason first (R2 F56)
    });
  }
  const bv = r?.scalars?.beta;
  S.dom.betaLine.hidden = !isNum(bv);
  if (isNum(bv)) S.dom.betaLine.replaceChildren(tex(String.raw`\beta`), h("span.bl-eq", " = "), h("span.bl-v", fmt(bv)), " ",
    tagChip(normTag(r.provenance?.beta?.tag) || normTag(r.tag_chain), { size: "sm" }), h("span.bl-cap", "share of emission into the mode"));
  const odd = shown.length % 2;
  S.dom.readouts.classList.toggle("is-odd", !!odd);
  renderSampler(r?.sampler_check);
  // charts
  const tag = r ? r.tag_chain : null;
  S.charts.tcurve.setTag(tag);
  S.charts.hom.setTag(tag);
  S.charts.series.setTag(S.series ? widestOf(S.series.series?.tag) : null);
  const running = S.runState === "running";
  S.charts.series.setEmpty(running && S.mode === "series" ? loadingPlate() : emptyState({ title: "No series yet", body: "Choose Series, pick a parameter and observables, then RUN.", iconName: "chart" }));
  S.charts.tcurve.setEmpty(running && S.mode === "tsweep" ? loadingPlate() : emptyState({
    title: r && (r.curves?.T_hs || []).length <= 1 ? "Single temperature" : "No T sweep yet",
    body: r && (r.curves?.T_hs || []).length <= 1 ? "Run a T sweep to draw the curves against temperature." : "Choose T sweep and RUN.", iconName: "chart" }));
  S.charts.hom.setEmpty(emptyState({ title: "No HOM curve", body: r ? (r.scalars?.series_unavailable?.hom_vs_dt || "This drive and solver return no photon-separation curve.") : "Runs of pulsed drives fill this plot.", iconName: "chart" }));
  // P2-2: a chart that does not apply to the current mode collapses to its one-line hint
  const tPts = (r?.curves?.T_hs || []).length;
  S.charts.series.el.classList.toggle("is-hint", !S.series && !(running && S.mode === "series"));
  S.charts.tcurve.el.classList.toggle("is-hint", tPts <= 1 && !(running && S.mode === "tsweep"));
  S.charts.hom.el.classList.toggle("is-hint", !homSeries());
  if (!S.series) S.charts.series.setTitle("Series", "Choose Series, pick a parameter and observables, then RUN.");
  if (tPts <= 1) S.charts.tcurve.setTitle("Against temperature", r ? "Single temperature: run a T sweep to draw the curves." : "Choose T sweep and RUN.");
  S.charts.hom.setTitle("HOM visibility against photon separation", homSeries() ? "Falls only if the dot's line drifts slowly (spectral diffusion)."
    : r ? (r.scalars?.series_unavailable?.hom_vs_dt || "This drive and solver return no photon-separation curve.") : "Runs of pulsed drives fill this plot.");
  syncTrendNote();
  S.charts.series.render();
  S.charts.tcurve.render();
  S.charts.hom.render();
  // notes
  const notes = s.notes || [];
  S.dom.notes.hidden = !notes.length;
  S.dom.notes.querySelector(".drawer-count").textContent = notes.length ? `${notes.length}` : "";
  clear(S.dom.notes.querySelector(".drawer-body")).append(...notes.map((n) => h("p.pf-note", richText(n))));
}

/** P2-12: a g2 that falls as T rises (or turns over) is flagged in one line; the note states the trend, not a cause. */
function syncTrendNote() {
  const el = S?.dom?.trendNote;
  if (!el) return;
  const T = S.run?.curves?.T_hs, g = S.run?.curves?.g2;
  let msg = "";
  if (Array.isArray(T) && Array.isArray(g) && T.length > 2 && g.length === T.length) {
    const pts = T.map((t, i) => [t, g[i]]).filter((p) => isNum(p[1]));
    const d = pts.slice(1).map((p, i) => Math.sign(p[1] - pts[i][1])).filter((x) => x !== 0);
    const ups = d.filter((x) => x > 0).length, downs = d.filter((x) => x < 0).length;
    if (pts.length > 2 && downs && !ups) msg = `g²(0) falls as T rises in this sweep (${fmt(pts[0][1])} at ${fmt(pts[0][0])} K to ${fmt(pts[pts.length - 1][1])} at ${fmt(pts[pts.length - 1][0])} K), the reverse of the usual trend. This is what the model computes; the Model notes list the temperature terms it includes.`;
    else if (pts.length > 2 && downs && ups) msg = "g²(0) is not monotonic in T in this sweep: it turns over between the end points. This is what the model computes; the Model notes list the temperature terms it includes.";
  }
  el.textContent = msg;
  el.hidden = !msg;
}

function widestOf(tagMap) { return tagMap ? widest(Object.values(tagMap)) : null; }
function loadingPlate() { return h("div.chart-loading", skeleton("chart", { lines: 0 }), h("p", "Evaluating; the curve draws when the job finishes.")); }

const CAP_GREEK = new Set(["alpha", "beta", "gamma", "delta", "epsilon", "eta", "theta", "kappa", "lambda", "mu", "nu", "rho", "sigma", "tau", "phi",
  "omega", "Gamma", "Delta", "Theta", "Lambda", "Sigma", "Phi", "Omega"]);
/** ASCII formula caption from the engine ("tau = 1/(Gamma + k_nr)", "f_rep . B_fibre") -> rich text with each symbol as $TeX$. */
function captionRich(str) {
  return String(str).replace(/\b([A-Za-z]+)(\d)?(?:_([A-Za-z0-9]+))?\b/g, (m, w, d, sub) => {
    const greek = CAP_GREEK.has(w);
    if (!sub && !d && !greek) return m;
    if (!greek && w.length > 1) return m;                  // a word, or a snake_case id that is not a symbol
    const base = greek ? "\\" + w : w;
    const subs = [d, sub && (/^\d+$/.test(sub) ? sub : "\\mathrm{" + sub + "}")].filter(Boolean);
    return "$" + base + (subs.length ? "_{" + subs.join("") + "}" : "") + "$";
  }).replace(/ \. /g, " $\\cdot$ ");
}

/** KPI caption: one short plain line; the formula and convention detail sit behind "why". */
function captionFor(key, s) {
  const obs = (S.reg.observables || []).find((o) => o.id === key);
  const conv = obs?.conventions?.[0] || "intrinsic";
  const Conv = conv.charAt(0).toUpperCase() + conv.slice(1);
  if (key === "B_first_lens") return { line: `${Conv} brightness, first lens`, why: String(s.brightness_convention || `${conv} brightness at the first collection lens`).replace(/;\s*/g, ". ") };
  if (key === "hom_I") return { line: `${Conv} photon overlap`, why: String.raw`${conv} overlap of two photons. The pure-dephasing linewidth is $\Gamma_{\mathrm{ph}} = 2\gamma_{\mathrm{ph}}$.` };
  if (key === "g2_0") return { line: `${Conv}: source only`, why: String.raw`${conv} $g^{(2)}(0)$: no laser leakage and no dark counts are added.` };
  if (key === "n_ph") {
    const counted = s.solver === "onehole" ? ", with the chance that the injector is loaded correctly included." : ", averaged over all hole states.";
    return { line: "Photons out per clock cycle", why: "Photons that leave the cavity through the opened output in one clock cycle" + counted + String.raw` $B_{\mathrm{lens}}$ multiplies this by $\eta_{\mathrm{pol}}\,\beta\,\eta_{\mathrm{out}}$; the structure's $\eta_{\mathrm{out}}$ in this run is ` + `${fmt(s.eta_out)}.` };
  }
  const engine = s.captions?.[key];   // the engine's formula caption, chosen from the solver and the pulse/cw timing (audit 17)
  if (engine && (key === "rate_detected_Hz" || key === "tau_ps")) {
    return { line: key === "tau_ps" ? "Emission lifetime" : "Photons counted per second", why: captionRich(engine) };
  }
  if (key === "rate_detected_Hz") return { line: "Photons counted per second", why: String.raw`Detected rate $= f_{\mathrm{rep}}\,B_{\mathrm{fibre}}\,\eta_{\mathrm{optics}}\,\eta_{\mathrm{det}}$.` };
  if (key === "F_P_eff") return { line: "Extra decay rate from the cavity", why: String.raw`$F_{\mathrm P}$ is the additional rate ratio, so the total decay rate is $(1 + F_{\mathrm P}L)$ times the bare rate.` };
  if (key === "tau_ps") return { line: "Emission lifetime", why: String.raw`$\tau = 1/(\Gamma + k_{\mathrm{nr}})$: radiative plus non-radiative decay.` };
  return { line: Conv, why: "" };
}

// ---------------------------------------------------------------- charts
function stacked(rows, { xTitle, xLog = false } = {}) {
  const c = themeColors();
  const n = rows.length;
  const gap = n > 1 ? 0.07 : 0;
  const hh = (1 - gap * (n - 1)) / n;
  const data = [];
  const layout = baseLayout({ showlegend: false, hovermode: "x unified", margin: { l: 66, r: 18, t: 14, b: 44 } });
  layout.xaxis = { ...layout.xaxis, title: { text: xTitle }, type: xLog ? "log" : "linear", anchor: `y${n > 1 ? n : ""}` };
  rows.forEach((r, i) => {
    const tag = normTag(r.tag) || "A";
    const color = c.series[i % c.series.length];
    const id = i === 0 ? "y" : `y${i + 1}`;
    data.push({
      x: r.x, y: r.y.map((v) => (isNum(v) ? v : null)), type: "scatter", mode: "lines+markers", name: r.label, yaxis: id,
      line: { color, width: 2, dash: "solid" }, marker: { size: 6, color },
      connectgaps: false, hovertemplate: `${r.label} %{y:.4g} [${tag}]<extra></extra>`,
    });
    const top = 1 - i * (hh + gap);
    layout[i === 0 ? "yaxis" : `yaxis${i + 1}`] = { domain: [top - hh, top], title: { text: `${r.label}${r.unit ? ` (${r.unit})` : ""} [${tag}]`, font: { size: 12.5 } }, zeroline: false, ticks: "outside", exponentformat: "power" };
  });
  return { data, layout, nrows: n };
}

function labelOf(req) {
  const [id, conv] = String(req).split(":");
  const o = (S.reg.observables || []).find((x) => x.id === id);
  return `${o?.label || id}${conv ? ` (${conv})` : ""}`;
}
function unitOfReq(req) { return displayUnit((S.reg.observables || []).find((x) => x.id === String(req).split(":")[0])?.unit); }

function buildSeries() {
  const sr = S?.series?.series;
  if (!sr) return null;
  const gone = sr.unavailable || {};                      // R2 F56: requests that are NaN at every point, with the engine's reason
  const reqs = Object.keys(sr.y || {}).filter((q) => !(q in gone));
  const withheld = reqs.filter((q) => !normTag(sr.tag?.[q]));
  const rows = reqs.filter((q) => normTag(sr.tag?.[q])).map((q) => ({ x: sr.x, y: sr.y[q], label: labelOf(q), unit: unitOfReq(q), tag: sr.tag[q] }));
  if (!rows.length && Object.keys(gone).length) {
    S.charts.series.setTitle("Series", `unavailable: ${Object.entries(gone).map(([q, why]) => `${richPlain(labelOf(q))} (${why})`).join("; ")}`);
  }
  if (!rows.length) return withheld.length || Object.keys(gone).length ? { data: [], layout: {}, withheld: withheld.map(labelOf) } : null;
  const log = S.ser.log && S.series.spec_path === S.ser.path;
  const p = sr.path || S.series.spec_path;
  const out = stacked(rows, { xTitle: `${pathRich(p)}${sr.unit ? ` (${displayUnit(sr.unit)})` : ""}`, xLog: log });
  out.withheld = withheld.map(labelOf);
  S.charts.series.el.style.setProperty("--chart-h", `${Math.max(240, 118 * rows.length + 60)}px`);
  S.charts.series.setTitle("Series", `${richPlain(pathRich(p))} · ${sr.x.length} points${sr.failed?.length ? ` · ${sr.failed.length} failed (gaps)` : ""} · other inputs at their central values${Object.keys(gone).length ? ` · unavailable: ${Object.entries(gone).map(([q, why]) => `${richPlain(labelOf(q))} (${why})`).join("; ")}` : ""}`);
  return out;
}
function seriesTable() {
  const sr = S?.series?.series;
  if (!sr) return null;
  const reqs = Object.keys(sr.y);
  return { columns: [{ key: "x", label: pathRich(sr.path) }, ...reqs.map((q, i) => ({ key: `y${i}`, label: `${labelOf(q)} [${sr.tag?.[q] || "?"}]` }))], rows: sr.x.map((x, j) => Object.fromEntries([["x", x], ...reqs.map((q, i) => [`y${i}`, sr.y[q][j]])])) };
}

function curveRows() {
  const r = S?.run;
  const T = r?.curves?.T_hs;
  if (!T || T.length < 2) return null;
  const rows = [];
  for (const [key, label, unit] of [["g2", "$g^{(2)}(0)$", ""], ["hom_I", "$I_{\\mathrm{HOM}}$", ""], ["B_first_lens", "$B_{\\mathrm{lens}}$, first lens", ""], ["rate_detected_Hz", "Detected rate", "counts/s"], ["tau_ps", "$\\tau$", "ps"]]) {
    const y = r.curves[key];
    const provKey = key === "g2" ? "g2_0" : key;
    const tag = normTag(r.provenance?.[provKey]?.tag) || normTag(r.tag_chain);
    if (Array.isArray(y) && y.length === T.length && tag) rows.push({ x: T, y, label, unit, tag });
  }
  return rows.slice(0, 4);
}
function buildTCurve() {
  const rows = curveRows();
  if (!rows?.length) return null;
  S.charts.tcurve.el.style.setProperty("--chart-h", `${Math.max(240, 112 * rows.length + 60)}px`);
  S.charts.tcurve.setTitle("Against temperature", `${S.run.run_id} · ${S.run.T_grid.length} points · other inputs at their central values`);
  return stacked(rows, { xTitle: "T (K)" });
}
function tCurveTable() {
  const rows = curveRows();
  if (!rows) return null;
  return { columns: [{ key: "T", label: "T (K)" }, ...rows.map((r, i) => ({ key: `y${i}`, label: `${r.label} [${r.tag}]` }))], rows: rows[0].x.map((t, j) => Object.fromEntries([["T", t], ...rows.map((r, i) => [`y${i}`, r.y[j]])])) };
}

function homSeries() {
  const hs = S?.run?.series?.hom_vs_dt;
  if (!hs || !Array.isArray(hs.x) || !hs.x.length) return null;
  const tag = normTag(S.run.provenance?.hom_I?.tag) || normTag(S.run.tag_chain);
  return tag ? { ...hs, tag } : null;
}
function buildHom() {
  const hs = homSeries();
  if (!hs) return null;
  const out = stacked([{ x: hs.x, y: hs.y, label: "$I_{\\mathrm{HOM}}$", unit: "", tag: hs.tag }], { xTitle: `photon separation $\\Delta t$ (${hs.x_unit || "ns"})`, xLog: true });
  // a visibility lives in 0..1: axis 0..1.05 so a 0.90 curve does not read as 1; extended only when the data rise above that
  const ymax = Math.max(...hs.y.filter(isNum), 0);
  out.layout.yaxis = { ...out.layout.yaxis, range: [0, ymax > 1.05 ? ymax * 1.05 : 1.05] };
  return out;
}
function homTable() {
  const hs = homSeries();
  return hs ? { columns: [{ key: "x", label: `dt (${hs.x_unit || "ns"})` }, { key: "y", label: `$I_{\\mathrm{HOM}}$ [${hs.tag}]` }], rows: hs.x.map((x, i) => ({ x, y: hs.y[i] })) } : null;
}

// ================================================================ VIEWPORT
async function loadScene() {
  if (!S?.dom?.viewport) return;
  const seq = ++S.sceneSeq;
  const slot = S.dom.viewport;
  let scene = null;
  try {
    scene = await S.ctx.api.composeScene(S.spec);
  } catch (e) {
    if (!S || seq !== S.sceneSeq) return;
    flatPlate(slot, null, e.message);
    return;
  }
  if (!S || seq !== S.sceneSeq) return;
  S.sceneSpec = scene;
  const note = scene.catalog_id ? scene.catalog_id : "";
  S.dom.vmNote.textContent = note;
  S.dom.vmId.hidden = !note;
  const known = !scene.fallback && scene.builder && scene.builder !== "fallback2d" && scene.variant !== "fallback2d";
  if (!known) {
    try { S.scene?.dispose?.(); } catch { /* gone */ }
    S.scene = null;
    flatPlate(slot, scene);
    return;
  }
  // An identical descriptor (the open-time scene fetch and the post-validate one) must not rebuild the stage.
  const key = JSON.stringify(scene);
  if (S.scene && S.sceneKey === key) return;
  S.sceneKey = key;
  if (S.scene) { try { S.scene.update(scene); syncEmission(); return; } catch (e) { console.warn("scene update failed", e); try { S.scene.dispose(); } catch { /* gone */ } S.scene = null; } }
  let mod = null;
  try { mod = await import("../viz3d/index.js"); } catch { mod = null; }
  if (!S || seq !== S.sceneSeq) return;
  if (!mod?.mountScene) { flatPlate(slot, scene); return; }
  try {
    clear(slot);
    S.scene = mod.mountScene(slot, "device", scene, { theme: S.ctx.state.get("theme"), actions: { setCoupling: (on) => setCoupling(on) } });
    // a builder the viewer does not know ends up as a message panel: show the flat plate instead
    if (slot.dataset.mode === "unavailable") { S.scene.dispose(); S.scene = null; flatPlate(slot, scene); }
    else syncEmission();
  } catch (e) {
    console.warn("3D mount failed", e);
    S.scene = null;
    flatPlate(slot, scene, "3D view unavailable on this machine");
  }
}

/** fallback2d: a flat plate naming the chain, with the scene's own labels and catalog ID. */
function flatPlate(slot, scene, why) {
  const chain = AXES.map((a) => ({ a, e: entry(a.key) }));
  clear(slot).append(h("div.vp-placeholder", { dataset: { mode: "fallback2d" } },
    h("div.vp-plate",
      h("span.engrave", "No 3D model for this structure"),
      h("span.vp-sub", why || scene?.reason || "The viewer has no builder for it; the chain below is the device."),
      h("div.vp-chain", chain.map(({ a, e }) => h("div.vp-link", h("span.vp-lk", a.label), h("span.vp-lv", e.label)))),
      scene?.catalog_id ? h("span.vp-sub", scene.catalog_id) : null,
      null)));
}

// ================================================================ SAVE AS COMPOSED CARD
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
function saveAsPopover(anchor) {
  const suggest = S.card ? `${S.card}-edited` : `composed-${S.spec.structure.kind}-${S.spec.drive.kind}`.replace(/_/g, "-");
  const input = h("input.fr-num.save-name", { type: "text", id: "save-name", value: suggest.slice(0, 70), spellcheck: false, "aria-label": "Card name (lower-case slug)" });
  const msg = h("p.save-msg#save-msg");
  const go = h("button.btn.btn-outline.save-go", { type: "submit" }, icon("download", { size: 16 }), "Save");
  const check = () => {
    const v = input.value.trim();
    const shipped = S.ctx.cards().some((c) => c.name === v && !c.saved);
    const bad = !SLUG_RE.test(v) || v.length > 80;
    msg.textContent = bad ? "Use a lower-case slug: letters, digits and single hyphens." : shipped ? "That is a shipped card; it is never overwritten. Pick a new name." : `Saves cards/studio/${v}.yaml as a composed card.`;
    msg.dataset.state = bad || shipped ? "bad" : "ok";
    go.disabled = bad || shipped || !S.val?.ok;
    if (!S.val?.ok && !bad && !shipped) msg.textContent = "The spec is not valid yet; fix the plaque issues first.";
    return !go.disabled;
  };
  input.addEventListener("input", check);
  const form = h("form.save-form", {
    on: {
      submit: async (e) => {
        e.preventDefault();
        if (!check()) return;
        const name = input.value.trim();
        go.disabled = true;
        msg.textContent = "Saving";
        try {
          const r = await S.ctx.api.putJSON(`/api/cards/${encodeURIComponent(name)}`, { design: { name, platform: "composed", composed: clone(S.spec) } });
          await S.ctx.refreshCards?.();
          closePopover();
          // The last run is stored with the design only when it was made from exactly this spec; otherwise say so.
          let stored = null;
          if (S.run && S.runSpec && JSON.stringify(S.runSpec) === JSON.stringify(S.spec)) {
            try { stored = await S.ctx.api.putJSON(`/api/compose/saved-run/${encodeURIComponent(name)}`, { spec: clone(S.spec), run: S.run }); } catch { stored = null; }
          }
          const t = toast(stored ? `Design saved with its last run (spec ${stored.spec_hash})` : `Design saved as ${name} (run not saved)`, { kind: "ok", timeout: 6000 });
          if (t && r.path) t.title = r.path;   // the file path is a tooltip, never the message
          S.edits = 0;
          if (S.dom.dirty) S.dom.dirty.hidden = true;
          S.ctx.navigate(`#/compose/${name}`);
        } catch (err) {
          msg.textContent = err.status === 409 ? `Refused (409): ${err.message}` : err.message;
          msg.dataset.state = "bad";
          go.disabled = false;
        }
      },
    },
  }, h("h2.why-title", "Save as composed card"), h("label.save-label", { for: "save-name" }, "Card name"), input, msg, h("div.save-actions", go));
  popover(anchor, form, { label: "Save as composed card" });
  check();
  input.focus();
  input.select();
}
