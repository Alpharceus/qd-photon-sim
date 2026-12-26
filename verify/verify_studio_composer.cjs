// FSIM Studio Composer workspace: Playwright smoke + screenshots (devlib-p11).
//
// Usage: node verify/verify_studio_composer.cjs http://127.0.0.1:8772     (an already-running server)
//        node verify/verify_studio_composer.cjs                           (starts its own on 8793)
// Saving a composed card is exercised against a MOCKED PUT /api/cards/<slug> (the request body is
// asserted), so a server without a temp card folder never gets written to. No physics number is
// pinned: the checks look at structure, provenance chips, network calls and chart traces.
// Playwright resolves from .workers/studio/node/node_modules (NODE_PATH also honoured).
// Prints "N/N composer checks passed"; exits 0 iff all pass.

const path = require("path");
const fs = require("fs");

const ROOT = path.resolve(__dirname, "..");
const { startStudioServer } = require("./studio_server.cjs");
let BASE = (process.argv[2] || "").replace(/\/$/, "");
let OWN = null;
const SHOTS = path.join(ROOT, ".workers", "devlib", "shots");

function loadPlaywright() {
  const tries = [
    path.join(ROOT, ".workers", "studio", "node", "node_modules", "playwright-core"),
    path.join(ROOT, ".workers", "studio", "node", "node_modules", "playwright"),
    "playwright-core", "playwright",
  ];
  for (const t of tries) { try { return require(t); } catch { /* next */ } }
  console.error("playwright-core not found: npm i playwright-core under .workers/studio/node");
  process.exit(2);
}

const results = [];
function check(name, ok, detail = "") {
  results.push({ name, ok: !!ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
}

async function settle(page, ms = 600) { await page.waitForTimeout(ms); await page.evaluate(() => document.fonts.ready); }

async function b612Audit(page) {
  return page.evaluate(() => {
    const bad = [];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walker.nextNode())) {
      if (!/\d/.test(n.nodeValue)) continue;
      const el = n.parentElement;
      if (!el || !el.getClientRects().length) continue;
      if (/B612/i.test((getComputedStyle(el).fontFamily || "").split(",")[0])) bad.push(n.nodeValue.trim().slice(0, 20));
    }
    return bad;
  });
}

// Examples and Tiers are two menus on the "Start from:" row (popover lists), not chip rows.
async function openStart(page, kind) {
  await page.click(`.ws-compose .start-btn[data-menu="${kind}"]`);
  await page.waitForSelector(".start-pop .start-item", { timeout: 5000 });
  // popover() attaches its outside-click listener in a setTimeout(0): let it land before the menu is closed
  // (a menu closed within that tick leaves a stale listener that eats the next popover's first click).
  await page.waitForTimeout(300);
}
async function closeStart(page) {
  await page.keyboard.press("Escape");
  await page.waitForSelector(".start-pop", { state: "detached", timeout: 5000 }).catch(() => {});
}
async function pickExample(page, name) {
  await openStart(page, "examples");
  await page.click(`.start-pop .example-chip[data-example="${name}"]`);
  await page.waitForFunction((n) => document.querySelector(".ws-compose .start-examples")?.dataset.example === n, name, { timeout: 10000 });
}

async function waitRun(page, timeout = 120000) {
  await page.waitForFunction(() => {
    const s = document.querySelector(".ws-compose .status-word");
    return s && ["done", "error", "cancelled"].includes(s.dataset.state);
  }, null, { timeout });
  return page.$eval(".ws-compose .status-word", (el) => el.dataset.state);
}

(async () => {
  if (!BASE) { OWN = await startStudioServer(ROOT, 8793); BASE = OWN.base; }
  fs.mkdirSync(SHOTS, { recursive: true });
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({ args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  const errors = [];
  let mockedFailure = false;   // the failed-run capture answers 500 on purpose; its console line is not an app error
  page.on("console", (m) => { if (m.type() === "error" && !(mockedFailure && /status of 500/.test(m.text()))) errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  page.on("requestfailed", (r) => { if (!r.url().includes("/events")) errors.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`); });
  const notFound = [];
  page.on("response", (r) => { if (r.status() === 404) notFound.push(r.url().replace(BASE, "")); });
  const validates = [];
  page.on("request", (r) => { if (r.url().endsWith("/api/compose/validate")) validates.push(r.postData()); });
  let putBody = null;
  await page.route("**/api/cards/*", async (route) => {
    const req = route.request();
    if (req.method() === "PUT") {
      putBody = JSON.parse(req.postData() || "{}");
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ path: "cards/studio/mock.yaml", name: "mock" }) });
    } else if (req.method() === "GET" && putBody && req.url().endsWith("/composer-verify-card")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ name: "composer-verify-card", kind: "design", design: putBody.design, meta: {} }) });
    } else await route.continue();
  });

  // the Composer stores the last run beside a saved card; the card PUT is mocked, so the saved-run endpoint is mocked for the whole run
  let runPut = null, savedGet = null;
  await page.route("**/api/compose/saved-run/*", async (route) => {
    const req = route.request();
    if (req.method() === "PUT") {
      runPut = JSON.parse(req.postData() || "{}");
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ name: "composer-verify-card", spec_hash: "0123456789ab", saved: true }) });
    } else await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(savedGet || { name: "composer-verify-card", run: null, spec_hash: null, matches: false }) });
  });
  try {
    const reg = await (await fetch(`${BASE}/api/compose/registry`)).json();
    const AX = [["drive", "drives"], ["material", "materials"], ["structure", "structures"], ["setup", "setups"]];

    // ---------------------------------------------------------------- load
    await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
    await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
    await page.waitForFunction(() => document.querySelector(".ws-compose .plaque[data-status]"), null, { timeout: 60000 });   // the VALIDATING placeholder is also a .plaque but carries no status yet
    await settle(page);
    const rail = await page.$$eval(".rail-item", (els) => els.map((e) => e.dataset.ws));
    check("rail: Composer follows Designer, Papers present", rail.indexOf("design") + 1 === rail.indexOf("compose") && rail.includes("papers"), rail.join(","));
    const chips = await page.$$eval(".ws-compose .kind-chip", (els) => els.map((e) => e.dataset.axis));
    check("a kind chip on every axis of the chain", ["drive", "material", "structure", "setup"].every((a) => chips.includes(a)), chips.join(","));
    check("registry has entries on every axis", AX.every(([, k]) => (reg[k] || []).length > 0), AX.map(([, k]) => `${k}:${(reg[k] || []).length}`).join(" "));
    const plaque0 = await page.$eval(".ws-compose .plaque", (e) => e.dataset.status);
    check("default spec validates (plaque VALID)", plaque0 === "pass", plaque0);
    check("one 'Start from:' row holds the Examples and Tiers menus (no chip rows)", (await page.$$(".ws-compose .start-row .start-btn")).length === 2 && (await page.$$(".ws-compose .tier-strip")).length === 0 && /^Start from:/.test(await page.$eval(".ws-compose .start-row", (e) => e.textContent.trim())));
    await openStart(page, "tiers");
    const tierItems = await page.$$eval(".start-pop .tier-chip", (els) => els.map((e) => e.textContent));
    check("the Tiers menu lists the registry tiers", tierItems.length === (reg.tiers || []).length && (reg.tiers || []).length > 0, `${tierItems.length}`);
    await closeStart(page);
    const startCaps = await page.$$eval(".ws-compose .start-btn", (els) => els.map((e) => getComputedStyle(e).textTransform));
    check("Start-from menu names are sentence case, not engraved caps", startCaps.every((t) => t === "none"), startCaps.join(","));
    // R2 finish (FIN1): the 3D viewport keeps >= 380 px and the column scrolls (spec devlib-r2-fin1 item 1), so the temperature plate is no longer
    // in the first screenful at 1440x900. The check keeps its geometry (fully visible, above the run bar) but after scrolling the column to its end;
    // RUN itself (the run bar) must still be on screen without scrolling.
    await page.evaluate(() => { const t = document.querySelector(".ws-compose .board-table"); t.scrollTop = t.scrollHeight; });
    await page.waitForTimeout(150);
    const tp0 = await page.evaluate(() => { const t = document.querySelector(".ws-compose .temp-plate").getBoundingClientRect(); const rb = document.querySelector(".ws-compose .runbar").getBoundingClientRect(); return { top: t.top, bottom: t.bottom, vh: window.innerHeight, rb: rb.top, rbBottom: rb.bottom }; });
    check("the temperature plate is fully visible at 1440x900 once the column is scrolled to its end, and the run bar is on screen", tp0.top >= 48 && tp0.bottom <= Math.min(tp0.vh, tp0.rb + 1) && tp0.rbBottom <= tp0.vh + 1, JSON.stringify(tp0));
    await page.evaluate(() => { document.querySelector(".ws-compose .board-table").scrollTop = 0; });
    const pq0 = await page.$eval(".ws-compose .plaque", (e) => ({ line: e.classList.contains("plaque-line"), bg: getComputedStyle(e).backgroundColor, word: e.querySelector(".plaque-word").textContent }));
    check("before a run the validity is an outline status line, not a filled plaque", pq0.line && /VALID/.test(pq0.word) && (pq0.bg === "rgba(0, 0, 0, 0)" || pq0.bg === "transparent"), JSON.stringify(pq0));
    const hint0 = await page.$eval(".ws-compose .shelf-hint", (e) => ({ hidden: e.hidden, t: e.textContent }));
    check("the empty shelf says 'Press RUN to fill these (about ...)'", !hint0.hidden && /Press RUN to fill these/.test(hint0.t), hint0.t);
    const ids0 = await page.$$eval(".ws-compose .id-k", (els) => els.map((e) => e.textContent));
    check("the device ID is labelled DEVICE", ids0.includes("DEVICE"), ids0.join(","));
    check("the Composer subtitle is three steps", (await page.$$(".ws-compose .board-steps li")).length === 3);
    const ctxCard = await page.$eval(".ctx-card", (e) => ({ hidden: e.hidden, disp: getComputedStyle(e).display }));
    check("the Designer's card selector is hidden on #/compose", ctxCard.hidden && ctxCard.disp === "none", JSON.stringify(ctxCard));
    const kcH = await page.$$eval(".ws-compose .kind-chip", (els) => els.map((e) => Math.round(e.getBoundingClientRect().height)));
    check("kind chips are one line (short label, full label in the picker)", kcH.every((x) => x <= 34), kcH.join(","));
    const mvk = await page.$$eval(".ws-compose .mv-k", (els) => els.map((e) => e.textContent));
    check("mount summaries show no raw snake_case names", mvk.every((t) => !/_/.test(t)), mvk.join(","));

    // ---------------------------------------------------------------- pickers on every axis
    for (const [axis, regKey] of AX) {
      await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
      await page.waitForSelector(".cp-entry", { timeout: 10000 });
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 60000 });
      const info = await page.$$eval(".cp-entry", (els) => els.map((e) => ({ kind: e.dataset.kind, status: e.dataset.status, dis: e.getAttribute("aria-disabled") === "true", txt: e.textContent })));
      const ready = (reg[regKey] || []).filter((e) => e.status === "ready").length;
      check(`picker ${axis}: one card per registry entry, with summary text`, info.length === reg[regKey].length && info.every((i) => i.txt.length > 20), `${info.length}/${reg[regKey].length}`);
      const np = info.filter((i) => i.status === "needs_physics");
      check(`picker ${axis}: needs_physics entries are greyed, say "awaiting physics" and are not selectable`, np.every((i) => i.dis && /awaiting physics/.test(i.txt)), `${np.length} awaiting; ${ready} ready`);
      if (axis === "drive" && np.length) {
        const before = await page.$eval(`.ws-compose .kind-chip[data-axis="drive"]`, (e) => e.dataset.kind);
        await page.click(`.cp-entry[data-kind="${np[0].kind}"]`, { force: true });
        await page.waitForTimeout(200);
        const after = await page.$eval(`.ws-compose .kind-chip[data-axis="drive"]`, (e) => e.dataset.kind);
        check("clicking an awaiting-physics entry changes nothing", before === after && (await page.$(".cp-entry")) !== null);
      }
      const dashed = await page.$$eval(".cp-entry[aria-disabled='true'], .cp-entry[data-incompatible='true']", (els) => els.every((e) => getComputedStyle(e).borderTopStyle === "dashed"));
      check(`picker ${axis}: greyed entries carry a dashed rim`, dashed);
      // BAND: aria-disabled is for truly blocked entries only; a greyed-but-selectable one says why through aria-describedby
      const sem = await page.$$eval(".cp-entry", (els) => els.map((e) => ({ status: e.dataset.status, incompat: e.dataset.incompatible === "true", dis: e.getAttribute("aria-disabled"), desc: e.getAttribute("aria-describedby"), descText: e.getAttribute("aria-describedby") ? (document.getElementById(e.getAttribute("aria-describedby"))?.textContent || "").trim() : "" })));
      check(`BAND picker ${axis}: greyed-but-selectable entries carry no aria-disabled, and name their reason with aria-describedby`, sem.filter((x) => x.incompat).every((x) => x.dis === null && x.status !== "needs_physics" && x.descText.length > 10), JSON.stringify(sem.filter((x) => x.incompat).slice(0, 3)));
      check(`BAND picker ${axis}: aria-disabled marks exactly the blocked (awaiting physics) entries`, sem.every((x) => (x.dis === "true") === (x.status === "needs_physics")), JSON.stringify(sem.filter((x) => (x.dis === "true") !== (x.status === "needs_physics")).slice(0, 3)));
      await page.keyboard.press("Escape");
      await page.waitForSelector(".cp-entry", { state: "detached", timeout: 5000 });
    }

    // ---------------------------------------------------------------- swap a structure
    await page.click(`.ws-compose .kind-chip[data-axis="structure"]`);
    await page.waitForSelector(".cp-entry");
    await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 60000 });
    const cur = await page.$eval(`.ws-compose .kind-chip[data-axis="structure"]`, (e) => e.dataset.kind);
    const alt = await page.$$eval(".cp-entry", (els, c) => els.filter((e) => e.dataset.kind !== c && e.getAttribute("aria-disabled") !== "true" && e.dataset.incompatible !== "true").map((e) => e.dataset.kind), cur);
    check("at least one other structure is selectable from the default chain", alt.length > 0, alt.slice(0, 4).join(","));
    const sceneBefore = await page.evaluate(() => document.querySelector(".ws-compose .vm-note")?.textContent || "");
    const nV0 = validates.length;
    let picked = null;
    for (const k of alt) {
      await page.click(`.cp-entry[data-kind="${k}"]`);
      await page.waitForFunction((kk) => document.querySelector(`.ws-compose .kind-chip[data-axis="structure"]`)?.dataset.kind === kk, k, { timeout: 5000 });
      await page.waitForTimeout(900);
      picked = k;
      break;
    }
    const swapped = await page.$eval(`.ws-compose .kind-chip[data-axis="structure"]`, (e) => e.dataset.kind);
    check("picking a structure swaps the chip and revalidates", swapped === picked && picked !== cur && validates.length > nV0, `${cur} -> ${swapped}`);
    await page.waitForFunction(() => { const v = document.querySelector(".ws-compose .viewport-slot"); return v && (v.dataset.ready === "1" || v.querySelector("[data-mode='fallback2d']") || v.querySelector(".v3-message")); }, null, { timeout: 30000 }).catch(() => {});
    const sceneAfter = await page.evaluate(() => document.querySelector(".ws-compose .vm-note")?.textContent || "");
    const vpState = await page.evaluate(() => { const v = document.querySelector(".ws-compose .viewport-slot"); return { mode: v?.dataset.mode || v?.querySelector("[data-mode]")?.dataset.mode || "", kids: v?.children.length || 0 }; });
    check("the viewport shows the chosen structure (3D builder or the flat fallback plate) with a catalog ID", sceneAfter.startsWith("FS-") && sceneAfter !== sceneBefore && vpState.kids > 0, `${sceneBefore} -> ${sceneAfter}; mode=${vpState.mode}`);
    // restore a runnable chain if the swap broke it
    let ok = await page.$eval(".ws-compose .plaque", (e) => e.dataset.status);
    if (ok !== "pass") {
      await page.click(`.ws-compose .kind-chip[data-axis="structure"]`);
      await page.waitForSelector(".cp-entry");
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 60000 });
      await page.click(`.cp-entry[data-kind="${cur}"]`);
      await page.waitForTimeout(900);
    }
    ok = await page.$eval(".ws-compose .plaque", (e) => e.dataset.status);
    check("chain valid again before the run", ok === "pass", ok);

    // ---------------------------------------------------------------- parameter sheet
    await page.click(`.ws-compose .mount-body[data-axis="structure"]`);
    await page.waitForSelector(".ws-compose .sheet .field-row");
    await page.waitForTimeout(500);
    const sheetBox = await page.evaluate(() => { const r = document.querySelector(".ws-compose .sheet").getBoundingClientRect(); return { top: r.top, bottom: r.bottom, vh: window.innerHeight }; });
    check("opening a mount's sheet scrolls it into view (its header is on screen)", sheetBox.top >= 40 && sheetBox.top < sheetBox.vh - 120, JSON.stringify(sheetBox));
    const labs = await page.$$eval(".ws-compose .sheet .fr-label", (els) => els.map((e) => e.textContent));
    check("sheet labels are symbols or plain words, not raw snake_case", labs.length > 0 && labs.every((t) => !/_/.test(t)), labs.slice(0, 6).join(" | "));
    const nField = await page.$$eval(".ws-compose .sheet .pf-item", (e) => e.length);
    if (nField > 12) {
      check("a sheet of more than 12 fields has a filter box", (await page.$(".ws-compose .sheet .pf-filter")) !== null, `${nField} fields`);
      await page.fill(".ws-compose .sheet .pf-filter", "zzzz-no-such-field");
      await page.waitForTimeout(150);
      const shown = await page.$$eval(".ws-compose .sheet .pf-item:not([hidden])", (e) => e.length);
      await page.fill(".ws-compose .sheet .pf-filter", "");
      await page.waitForTimeout(150);
      check("the filter hides non-matching fields and restores them", shown === 0 && (await page.$$eval(".ws-compose .sheet .pf-item:not([hidden])", (e) => e.length)) > 0);
    }
    await page.screenshot({ path: path.join(SHOTS, "finish-composer-sheet-open.png") });
    const nRows = await page.$$eval(".ws-compose .sheet .field-row", (e) => e.length);
    const nTagsel = await page.$$eval(".ws-compose .sheet .pf-tagsel", (e) => e.length);
    check("parameter sheet is generated from the registry (rows with tag selectors)", nRows > 0 && nTagsel === nRows, `${nRows} rows`);
    const numRow = await page.$(".ws-compose .sheet .pf-item .fr-point input.fr-num");
    const nV1 = validates.length;
    if (numRow) {
      const before = await numRow.inputValue();
      const bump = String(Number(before || 1) * 1.01 + 0.01);
      await numRow.fill(bump);
      await numRow.press("Tab");
      await page.waitForTimeout(700);
      check("editing a parameter triggers validate", validates.length > nV1);
      const edited = await page.$$eval(".ws-compose .sheet .pf-item.is-edited", (els) => els.map((e) => ({ style: getComputedStyle(e).borderTopStyle, tag: e.dataset.tag })));
      check("an edited leaf gets a dashed rim and the assumption tag [A]", edited.length >= 1 && edited[0].style === "dashed" && edited[0].tag === "A", JSON.stringify(edited[0] || {}));
      const mountVal = await page.$$eval(`.ws-compose .mount[data-axis="structure"] .mount-foot`, (e) => e[0]?.textContent || "");
      check("the mount foot counts the edit", /1 edited|edited/.test(mountVal), mountVal);
      await page.click(".ws-compose .sheet .pf-item.is-edited .pf-reset");
      await page.waitForTimeout(500);
    } else check("editing a parameter triggers validate", false, "no numeric row on this structure");
    // advanced group folded
    const adv = await page.$(".ws-compose .sheet .pf-adv");
    if (adv) check("advanced parameters are folded by default", !(await adv.evaluate((e) => e.open)));
    await page.click(`.ws-compose .mount-body[data-axis="structure"]`);

    // ---------------------------------------------------------------- run: point
    await page.waitForFunction(() => !document.querySelector(".ws-compose .run-key")?.disabled, null, { timeout: 30000 });
    await page.click(".ws-compose .run-key");
    const st = await waitRun(page);
    check("RUN (point) completes", st === "done", st);
    await settle(page, 500);
    const ro = await page.$$eval(".ws-compose .readouts .readout", (els) => els.map((e) => ({ k: e.dataset.readout, state: e.dataset.state, tag: !!e.querySelector(".tag"), cap: e.querySelector(".ro-caption")?.textContent || "" })));
    check("six readouts, each with a value", ro.length === 6 && ro.every((r) => r.state === "value"), JSON.stringify(ro.map((r) => `${r.k}:${r.state}`)));
    check("every readout number carries a provenance tag chip", ro.every((r) => r.tag));
    check("every readout names its convention", ro.every((r) => r.cap.length > 3));
    const roSym = await page.$$eval(".ws-compose .readouts .ro-label", (els) => els.map((e) => ({ t: e.textContent, k: [...e.querySelectorAll(".katex")].map((x) => getComputedStyle(x.closest(".math")).textTransform), sup: !!e.querySelector(".katex .msupsub"), n: e.querySelectorAll(".katex").length })));
    check("KPI symbols are KaTeX notation and not upper-cased (g(2)(0) with a superscript, F_P, I_HOM, B_lens, tau)", roSym.filter((r) => r.n).length >= 4 && roSym.every((r) => r.k.every((x) => x === "none")) && roSym.some((r) => r.sup) && !roSym.some((r) => /^T$/.test(r.t)), JSON.stringify(roSym.map((r) => r.t)));
    const caps = await page.$$eval(".ws-compose .readouts .ro-caption", (els) => els.map((e) => e.textContent.length));
    check("KPI captions are one short line; the formula sits behind 'why'", caps.every((n) => n <= 50) && (await page.$$(".ws-compose .readouts .ro-why:not([hidden])")).length >= 4, caps.join(","));
    await page.click('.ws-compose .readout[data-readout="g2_0"] .ro-why');
    await page.waitForSelector(".popover .why-lede", { timeout: 3000 });
    check("'why' opens the formula", (await page.$eval(".popover .why-lede", (e) => e.textContent.length)) > 20);
    await page.waitForTimeout(300);   // popover()'s outside-click listener lands in a setTimeout(0)
    await page.keyboard.press("Escape");
    const plaque1 = await page.$eval(".ws-compose .plaque", (e) => ({ s: e.dataset.status, t: e.textContent, line: e.classList.contains("plaque-line") }));
    check("after a run the plaque is the filled result plaque", !plaque1.line && /RESULT/.test(plaque1.t), plaque1.t.slice(0, 30));
    const hint1 = await page.$eval(".ws-compose .shelf-hint", (e) => e.hidden);
    check("the 'Press RUN' hint is gone once the shelf is filled", hint1 === true);
    const ctxBox = await page.evaluate(() => {
      const els = [...document.querySelectorAll(".ctxbar > *")].filter((e) => e.offsetParent !== null && e.getBoundingClientRect().width > 0).map((e) => ({ c: e.className || e.id, l: e.getBoundingClientRect().left, r: e.getBoundingClientRect().right })).sort((a, b) => a.l - b.l);
      const bad = []; for (let i = 1; i < els.length; i++) if (els[i].l < els[i - 1].r - 1) bad.push(`${els[i - 1].c}/${els[i].c}`);
      const chip = document.querySelector("#run-chip").getBoundingClientRect();
      return { bad, chipRight: chip.right, vw: window.innerWidth };
    });
    check("top bar: no two items overlap at 1440 after a run, the run chip stays inside", ctxBox.bad.length === 0 && ctxBox.chipRight <= ctxBox.vw, JSON.stringify(ctxBox));
    check("plaque shows solver, regime and the phonon note after a run", /solver/.test(plaque1.t) && /regime/.test(plaque1.t) && /phonon/i.test(plaque1.t), plaque1.t.slice(0, 120));
    const beamA = await page.$eval(".ws-compose .beam", (e) => Number(e.dataset.alpha));
    check("the beam follows the run (alpha above rest level)", beamA > 0.45, String(beamA));

    // ---------------------------------------------------------------- run: T sweep
    await page.click('.ws-compose .seg[data-value="tsweep"]');
    await page.waitForTimeout(200);
    await page.click(".ws-compose .run-key");
    const st2 = await waitRun(page);
    check("RUN (T sweep) completes", st2 === "done", st2);
    await page.waitForFunction(() => document.querySelector('.ws-compose [data-chart="tcurve"] .chart-plot .main-svg'), null, { timeout: 30000 }).catch(() => {});
    const tc = await page.$eval('.ws-compose [data-chart="tcurve"] .chart-plot', (gd) => ({ n: (gd.data || []).length, pts: (gd.data?.[0]?.x || []).length })).catch(() => ({ n: 0, pts: 0 }));
    check("T sweep draws curves against temperature", tc.n >= 1 && tc.pts > 1, JSON.stringify(tc));

    // ---------------------------------------------------------------- run: series
    await page.click('.ws-compose .seg[data-value="series"]');
    await page.waitForSelector(".ws-compose .rb-series .rb-path");
    const nPaths = await page.$$eval(".ws-compose .rb-path option", (e) => e.length);
    check("series x offers T_K and the sweepable parameters of the chain", nPaths >= 2, `${nPaths} paths`);
    await page.click(".ws-compose .run-key");
    const st3 = await waitRun(page);
    check("series run completes", st3 === "done", st3);
    await page.waitForFunction(() => document.querySelector('.ws-compose [data-chart="series"] .chart-plot .main-svg'), null, { timeout: 30000 }).catch(() => {});
    const sr = await page.$eval('.ws-compose [data-chart="series"] .chart-plot', (gd) => (gd.data || []).map((t) => ({ dash: t.line?.dash, w: t.line?.width, n: (t.x || []).length, name: t.name }))).catch(() => []);
    check("series chart is drawn with one trace per observable", sr.length >= 1 && sr.every((t) => t.n >= 2), JSON.stringify(sr));
    check("series traces follow the tag dash grammar (no dotted; dashed >= 2.5 px)", sr.every((t) => t.dash !== "dot" && (t.dash !== "dash" && t.dash !== "longdash" || t.w >= 2.5)), JSON.stringify(sr.map((t) => `${t.dash}:${t.w}`)));
    check("an [A] series trace is dashed at >= 2.5 px", sr.some((t) => t.dash === "dash" && t.w >= 2.5) || sr.every((t) => t.dash === "solid"), JSON.stringify(sr.map((t) => `${t.dash}:${t.w}`)));
    const aChip = await page.evaluate(() => { const t = document.querySelector(".ws-compose .tag-a"); if (!t) return null; const s = getComputedStyle(t); return { style: s.borderTopStyle, w: parseFloat(s.borderTopWidth) }; });
    check("an [A] tag chip is a dashed outline", aChip && aChip.style === "dashed" && aChip.w >= 1, JSON.stringify(aChip));

    // ---------------------------------------------------------------- fix2: exports, log sliders, observable requests, wording
    async function dl(sel) {
      const [d] = await Promise.all([page.waitForEvent("download", { timeout: 20000 }), page.click(sel)]);
      const p = await d.path();
      return { name: d.suggestedFilename(), text: p ? fs.readFileSync(p, "utf8") : "", bytes: p ? fs.statSync(p).size : 0 };
    }
    const exJ = await dl('.ws-compose .export-bar [data-export="json"]').catch((e) => ({ name: "", text: "", err: e.message }));
    let exDoc = {}; try { exDoc = JSON.parse(exJ.text); } catch { /* reported below */ }
    check("Export JSON downloads the series with schema, versions (core hash), spec and the tag legend",
      /\.json$/.test(exJ.name) && exDoc.schema === "fsim-export/1" && exDoc.kind === "composer-series" && /^[0-9a-f]{16,}$/.test(exDoc.versions?.fsim_core_hash || "")
      && exDoc.spec?.schema === "fsim-composed/1" && exDoc.tag_legend?.DR && Object.keys(exDoc.series?.series?.y || {}).length >= 1, `${exJ.name} ${exJ.err || ""}`);
    const exC = await dl('.ws-compose .export-bar [data-export="csv"]').catch((e) => ({ name: "", text: "", err: e.message }));
    const csvLines = exC.text.split("\n");
    const csvHead = csvLines.filter((l) => l.startsWith("# "));
    const csvCols = (csvLines.find((l) => !l.startsWith("#")) || "").split(",");
    check("Export CSV carries # header lines (schema, versions, tags) and a tag column per value column",
      /\.csv$/.test(exC.name) && csvHead.some((l) => l.includes("fsim-export/1")) && csvHead.some((l) => l.includes("fsim_core_hash")) && csvCols.length >= 3 && csvCols.some((c) => / tag$/.test(c))
      && csvLines.filter((l) => l && !l.startsWith("#")).length >= 3, `${exC.name} ${csvCols.join("|").slice(0, 80)}`);
    for (const fmt of ["PNG", "SVG"]) {
      const ex = await dl(`.ws-compose [data-chart="series"] .chart-tool:has-text("${fmt}")`).catch((e) => ({ name: "", bytes: 0, err: e.message }));
      check(`chart ${fmt} export downloads a non-empty file (the audit's timeouts came from clicking an empty chart's button)`, ex.name.endsWith(`.${fmt.toLowerCase()}`) && ex.bytes > 500, `${ex.name} ${ex.bytes} ${ex.err || ""}`);
    }
    await page.click(".ws-compose .rb-obs summary").catch(() => {});
    const obsReq = await page.$$eval(".ws-compose .rb-obs input[data-obs]", (els) => els.map((e) => e.dataset.obs));
    const multi = (reg.observables || []).filter((o) => (o.conventions || ["intrinsic"]).length > 1 || (o.conventions || ["intrinsic"])[0] !== "intrinsic");
    check("every Series observable request names a convention the registry lists (no bare 'hom_V')",
      multi.length > 0 && multi.every((o) => o.conventions.every((c) => obsReq.includes(c === "intrinsic" ? o.id : `${o.id}:${c}`)) && !(o.conventions[0] !== "intrinsic" && obsReq.includes(o.id))), `${obsReq.length} requests`);
    const sm = await page.evaluate(async () => { const m = await import("/js/ui/fieldRow.js"); const lin = m.sliderMap([2, 10], "lin"), lg = m.sliderMap([100, 1e7], "log"); return { lin: lin.fromPos(0.5), lg: lg.fromPos(0.5), back: lg.toPos(1e5), sig: m.sigFig(0.7596331234) }; });
    check("a log-scale slider maps the midpoint to sqrt(lo x hi); a linear one to the mean; sigFig trims to 5 digits",
      Math.abs(sm.lg / Math.sqrt(100 * 1e7) - 1) < 1e-9 && sm.lin === 6 && Math.abs(sm.back - 0.6) < 1e-9 && sm.sig === "0.75963", JSON.stringify(sm));
    // the same in the DOM: the first log-scale parameter of the current chain
    const chainKinds = Object.fromEntries(await page.$$eval(".ws-compose .kind-chip", (els) => els.map((e) => [e.dataset.axis, e.dataset.kind])));
    let logHit = null;
    for (const [ax, plural] of AX) {
      const ent = (reg[plural] || []).find((e) => e.kind === chainKinds[ax]);
      const p = (ent?.params || []).find((q) => q.scale === "log" && q.lo > 0 && q.hi > q.lo && typeof q.default === "number");
      if (p) { logHit = { ax, p }; break; }
    }
    if (logHit) {
      await page.click(`.ws-compose .mount-body[data-axis="${logHit.ax}"]`);
      await page.waitForSelector(`.ws-compose .sheet .field-row[data-path="${logHit.ax}.${logHit.p.name}"]`, { timeout: 8000 });
      const got = await page.$eval(`.ws-compose .sheet .field-row[data-path="${logHit.ax}.${logHit.p.name}"]`, (row) => {
        const sl = row.querySelector(".fr-slider"); if (!sl) return null;
        sl.value = "0.5"; sl.dispatchEvent(new Event("input", { bubbles: true }));
        return { scale: sl.dataset.scale, v: Number(row.querySelector(".fr-point .fr-num").value) };
      });
      const want = Math.sqrt(logHit.p.lo * logHit.p.hi);
      check(`the slider of log-scale ${logHit.ax}.${logHit.p.name} moves logarithmically (midpoint = sqrt(lo x hi))`, got && got.scale === "log" && Math.abs(got.v / want - 1) < 1e-3, JSON.stringify({ got, want }));
      const clipped = await page.$$eval(".ws-compose .sheet .fr-num", (els) => els.filter((e) => e.offsetParent && e.scrollWidth > e.clientWidth + 1).map((e) => e.value));
      check("no numeric field in the open sheet clips its value", clipped.length === 0, JSON.stringify(clipped.slice(0, 4)));
      const rangeTitles = await page.$$eval(".ws-compose .sheet .fr-rangebtn", (els) => els.map((e) => e.title));
      check("the Composer's range toggle no longer promises an envelope run (it says a point run uses the central value)",
        rangeTitles.length > 0 && rangeTitles.every((t) => !/envelope/i.test(t) && /central value/.test(t)), rangeTitles[0] || "none");
      await page.click(`.ws-compose .mount-body[data-axis="${logHit.ax}"]`);
    } else check("a log-scale parameter exists in the current chain", false, "none found");
    const kpiSym = await page.evaluate(() => { const k = document.querySelector(".ws-compose .ro-label .katex"); const l = document.querySelector(".ws-compose .ro-label"); return k && l ? parseFloat(getComputedStyle(k).fontSize) / parseFloat(getComputedStyle(l).fontSize) : 0; });
    check("KPI tile symbols are set one step larger than the label text", kpiSym >= 1.3, String(kpiSym));

    // ---------------------------------------------------------------- visual contract
    check("no B612 numerals", (await b612Audit(page)).length === 0);
    const beamFill = await page.evaluate(() => {
      const probe = document.createElement("i"); probe.style.color = "var(--beam)"; document.body.append(probe);
      const beam = getComputedStyle(probe).color; probe.remove();
      return [...document.querySelectorAll(".ws-compose button, .ws-compose .btn, .ws-compose .seg, .ws-compose .chip, .ws-compose .kind-chip")]
        .filter((e) => e.offsetParent !== null && getComputedStyle(e).backgroundColor === beam).map((e) => e.className);
    });
    check("only RUN carries the beam fill", beamFill.length === 1 && /run-key/.test(beamFill[0]), JSON.stringify(beamFill));
    const radii = await page.evaluate(() => [...document.querySelectorAll(".ws-compose .mount, .ws-compose .kind-chip, .ws-compose .btn, .ws-compose .fr-num, .ws-compose .plaque, .ws-compose .chart-card")].filter((e) => e.offsetParent !== null).map((e) => parseFloat(getComputedStyle(e).borderTopLeftRadius)).filter((r) => r > 2));
    check("plates, chips, buttons and inputs keep the 2 px corner", radii.length === 0, JSON.stringify(radii.slice(0, 5)));
    const src = fs.readFileSync(path.join(ROOT, "fsim_studio", "web", "js", "workspaces", "composer.js"), "utf8");
    const kinds = AX.flatMap(([, k]) => reg[k].map((e) => e.kind));
    const hits = kinds.filter((k) => new RegExp(`(^|[^A-Za-z0-9_])${k}([^A-Za-z0-9_]|$)`).test(src));
    check("composer.js names no registry kind (no per-kind branching)", hits.length === 0, hits.join(","));
    const forms = ["paramForm.js", "chipPicker.js"].flatMap((f) => { const t = fs.readFileSync(path.join(ROOT, "fsim_studio", "web", "js", "ui", f), "utf8"); return kinds.filter((k) => new RegExp(`(^|[^A-Za-z0-9_])${k}([^A-Za-z0-9_]|$)`).test(t)); });
    check("paramForm.js and chipPicker.js name no registry kind", forms.length === 0, forms.join(","));

    // ---------------------------------------------------------------- save as composed card
    await page.click(".ws-compose .bh-save");
    await page.waitForSelector(".save-form");
    await page.fill(".save-name", "composer-verify-card");
    await page.waitForTimeout(150);
    await page.click(".save-go");
    await page.waitForFunction(() => location.hash.startsWith("#/compose/"), null, { timeout: 8000 }).catch(() => {});
    check("Save as composed card PUTs {name, platform: composed, composed}", putBody && putBody.design && putBody.design.platform === "composed" && putBody.design.name === "composer-verify-card" && putBody.design.composed?.schema === "fsim-composed/1" && putBody.design.composed?.structure?.kind, JSON.stringify(putBody || {}).slice(0, 160));
    await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 30000 });
    const reopened = await page.$eval('.ws-compose .kind-chip[data-axis="structure"]', (e) => e.dataset.kind);
    check("the saved composed card reopens at #/compose/<name> with the same chain", reopened === putBody.design.composed.structure.kind, reopened);
    await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
    await page.waitForSelector(".ws-compose .mount .kind-chip");

    // ---------------------------------------------------------------- papers seed + route
    const papers = await (await fetch(`${BASE}/api/papers`)).json().catch(() => []);
    if (Array.isArray(papers) && papers.length) {
      const d = await (await fetch(`${BASE}/api/papers/${papers[0].id}/design`)).json();
      await page.evaluate((seed) => { sessionStorage.setItem("fsim-studio:compose-seed", JSON.stringify(seed)); }, { design: d.design, paper: papers[0].id, collapsed: d.collapsed, note: d.note });
      await page.goto(`${BASE}/#/design/x`, { waitUntil: "load" });
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      const note = await page.$eval(".compose-seed", (e) => e.textContent).catch(() => "");
      const left = await page.evaluate(() => sessionStorage.getItem("fsim-studio:compose-seed"));
      check("Open in Composer: the paper design loads, says where it came from, and the seed is consumed", new RegExp(`from paper ${papers[0].id}`).test(note) && left === null, note.slice(0, 80));
    } else check("Open in Composer: paper catalogue available", false, "no papers");
    await page.goto(`${BASE}/#/papers`, { waitUntil: "load" });
    await page.waitForSelector(".ws-papers .pp-plaque, .error-state", { timeout: 30000 }).catch(() => {});
    await page.waitForTimeout(500);
    check("#/papers routes to a workspace", !(await page.$(".error-state")) && (await page.$eval("#workspace", (e) => e.textContent.length)) > 50);

    // ---------------------------------------------------------------- examples row, default load, Fock tier (devlib-p11b)
    const exList = await (await fetch(`${BASE}/api/compose/examples`)).json();
    const viewportKind = () => page.evaluate(() => {
      const v = document.querySelector(".ws-compose .viewport-slot");
      return { canvas: !!v?.querySelector("canvas") && v?.dataset.mode === "webgl", fallback: !!v?.querySelector("[data-mode='fallback2d']") || v?.dataset.mode === "fallback", note: document.querySelector(".ws-compose .vm-note")?.textContent || "" };
    });
    const waitScene = () => page.waitForFunction(() => { const v = document.querySelector(".ws-compose .viewport-slot"); return v && (v.querySelector("canvas") || v.querySelector("[data-mode='fallback2d']")); }, null, { timeout: 30000 }).catch(() => {});
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`${BASE}/#/design/x`, { waitUntil: "load" });
    await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
    await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
    await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 }).catch(() => {});
    await waitScene();
    await settle(page, 1200);
    const defKinds = await page.$$eval(".ws-compose .kind-chip", (els) => Object.fromEntries(els.map((e) => [e.dataset.axis, e.dataset.kind])));
    const defEx = exList.find((e) => e.name === "example-pillar-resonant");
    check("default load is example-pillar-resonant (kinds match the example)", !!defEx && Object.keys(defKinds).every((a) => defKinds[a] === defEx.kinds[a]), JSON.stringify(defKinds));
    check("default example is named on the Examples menu button", (await page.$eval(".ws-compose .start-examples", (e) => e.dataset.example)) === "example-pillar-resonant");
    await openStart(page, "examples");
    check("the default example is marked in the Examples menu", (await page.$eval('.start-pop .example-chip[data-example="example-pillar-resonant"]', (e) => e.getAttribute("aria-pressed"))) === "true");
    await closeStart(page);
    let vk = await viewportKind();
    check("default load shows a real 3D builder (canvas, not the fallback plate)", vk.canvas && !vk.fallback, JSON.stringify(vk));
    check("default example validates (plaque VALID)", (await page.$eval(".ws-compose .plaque", (e) => e.dataset.status)) === "pass");
    await page.screenshot({ path: path.join(SHOTS, "composer-micropillar.png") });
    const v3 = await page.$$eval(".ws-compose .v3-readout-label", (els) => els.map((e) => e.textContent));
    check("3D readout labels are notation, not code names ('d um', 'lambda nm')", v3.length > 0 && !v3.some((t) => /\b(um|nm|lambda)\b|_/.test(t)), v3.join(" | "));
    const v3c = await page.evaluate(() => { const i = document.querySelector(".ws-compose .v3-slider input"); return i ? getComputedStyle(i).accentColor : null; });
    const beamCol = await page.evaluate(() => { const probe = document.createElement("i"); probe.style.color = "var(--beam)"; document.body.append(probe); const c = getComputedStyle(probe).color; probe.remove(); return c; });
    check("the 3D cut-away slider is ink, not beam red", v3c && v3c !== beamCol && !/255, 59, 47|210, 40, 30/.test(v3c), String(v3c));
    const notesOpen = await page.evaluate(() => [...document.querySelectorAll(".ws-compose .v3-notes-box")].some((d) => d.open));
    check("the 3D notes panel is collapsed by default", !notesOpen);
    await openStart(page, "examples");
    check("the Examples menu has one entry per example", (await page.$$(".start-pop .example-chip")).length === exList.length && exList.length >= 6, `${exList.length}`);
    await closeStart(page);
    for (const ex of exList) {
      await pickExample(page, ex.name);
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 }).catch(() => {});
      await waitScene();
      const kinds = await page.$$eval(".ws-compose .kind-chip", (els) => Object.fromEntries(els.map((e) => [e.dataset.axis, e.dataset.kind])));
      const st = await page.$eval(".ws-compose .plaque", (e) => e.dataset.status);
      check(`example chip ${ex.name}: loads its kinds and validates`, Object.keys(ex.kinds).every((a) => kinds[a] === ex.kinds[a]) && st === "pass", `${st}`);
      if (ex.name === "example-open-cavity-jc") {
        await settle(page, 1200);
        vk = await viewportKind();
        check("open-cavity example shows a 3D builder", vk.canvas && !vk.fallback, JSON.stringify(vk));
        await page.screenshot({ path: path.join(SHOTS, "composer-open-cavity.png") });
      }
    }
    // ---------------------------------------------------------------- ui3 / audit 17: formula captions come from the engine (scalars.captions)
    {
      const whyOf = async (key) => {
        await page.click(`.ws-compose .readout[data-readout="${key}"] .ro-why`);
        await page.waitForSelector(".popover .why-lede", { timeout: 5000 });
        const r = await page.$eval(".popover .why-lede", (e) => ({ text: (() => { const c = e.cloneNode(true); c.querySelectorAll(".katex-mathml").forEach((x) => x.remove()); return c.textContent; })(), tex: [...e.querySelectorAll(".math[data-tex]")].map((m) => m.dataset.tex) }));
        await page.keyboard.press("Escape");
        await page.waitForTimeout(300);
        return r;
      };
      const runHere = async () => {
        await page.waitForFunction(() => !document.querySelector(".ws-compose .run-key")?.disabled, null, { timeout: 60000 });
        await page.click(".ws-compose .run-key");
        return waitRun(page);
      };
      const hasFrep = (r) => r.tex.some((t) => /^f_\{\\mathrm\{rep\}\}$/.test(t));
      await pickExample(page, "example-open-cavity-jc");
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      const stJc = await runHere();
      const jcTau = await whyOf("tau_ps");
      const jcFlat = jcTau.text.replace(/\s+/g, " ");
      check("JC example: the lifetime caption is the engine's JC text (slowest Liouvillian decay), not the plain '1/(Gamma + k_nr)'",
        stJc === "done" && /slowest decay time/.test(jcFlat) && /Liouvillian/.test(jcFlat) && !/Purcell lifetime/.test(jcFlat) && /\bNOT\b/.test(jcFlat), `${stJc}; ${jcFlat.slice(0, 260)}`);
      check("JC lifetime caption is typeset (tau as a symbol, no 'tau =' ASCII)", jcTau.tex.some((t) => t === "\\tau") && !/\btau\b/.test(jcTau.text), jcTau.tex.join(" | "));
      await pickExample(page, "example-pillar-resonant");
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      const stP = await runHere();
      const pulsedRate = await whyOf("rate_detected_Hz");
      const pulsedTau = await whyOf("tau_ps");
      check("a pulsed default keeps f_rep in the detected-rate caption (typeset)", stP === "done" && hasFrep(pulsedRate) && !/no\s*f/.test(pulsedRate.text), `${stP}; ${pulsedRate.tex.join(" | ")}`);
      check("a non-JC solver keeps the Purcell lifetime caption, tau = 1/(Gamma + k_nr)", /Purcell lifetime/.test(pulsedTau.text) && pulsedTau.tex.some((t) => /^k_\{\\mathrm\{nr\}\}$/.test(t)), pulsedTau.text.slice(0, 100));
      // swap the drive to the cw resonant laser and run
      await page.click('.ws-compose .kind-chip[data-axis="drive"]');
      await page.waitForSelector(".cp-entry", { timeout: 15000 });
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
      const cwOk = await page.$('.cp-entry[data-kind="cw_resonant"]:not([aria-disabled="true"]):not([data-incompatible="true"])');
      if (cwOk) {
        await cwOk.click();
        await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === "cw_resonant", null, { timeout: 10000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
        const stCw = await runHere();
        const cwRate = await whyOf("rate_detected_Hz");
        // the cw caption says "(cw, no f_rep)": the phrase that denies the factor is allowed, a rep-rate factor is not
        const remain = cwRate.text.replace(/\s+/g, " ").replace(/no\s*f\s*rep/i, "");
        check("a cw drive's detected-rate caption has no f_rep factor", stCw === "done" && /cw/.test(cwRate.text) && !/f\s*rep/.test(remain) && /no\s*f\s*rep/i.test(cwRate.text.replace(/\s+/g, " ")), `${stCw}; ${cwRate.text.slice(0, 110)}`);
      } else check("a cw drive's detected-rate caption has no f_rep factor", false, "cw_resonant not selectable on the default stack");
    }
    await openStart(page, "tiers");
    const fockChip = await page.$('.start-pop .tier-chip[data-tier="fock"]');
    check("Fock tier entry is enabled", !!fockChip && !(await fockChip.isDisabled()));
    if (fockChip) {
      await fockChip.click();
      await page.waitForFunction(() => document.querySelector(".ws-compose .start-examples")?.dataset.example === "", null, { timeout: 10000 }).catch(() => {});
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status, null, { timeout: 60000 });
      const fk = await (await fetch(`${BASE}/api/compose/tier/fock`)).json();
      const kinds = await page.$$eval(".ws-compose .kind-chip", (els) => Object.fromEntries(els.map((e) => [e.dataset.axis, e.dataset.kind])));
      check("Fock chip opens the Fock source spec in the Composer", ["drive", "material", "structure", "setup"].every((a) => kinds[a] === fk.design.composed[a].kind), JSON.stringify(kinds));
    }

    // ---------------------------------------------------------------- states for the finish review (captured, and the failed run asserted)
    await page.setViewportSize({ width: 1440, height: 900 });
    // The registry's declared (material, structure) incompatibilities (registry_payload()["compat"], FIX-1A) grey the picker
    // entry with the reason as its text. The payload is injected here (every material x edge_ridge) so the UI side is tested
    // on its own; whatever the server declares itself is greyed the same way.
    const COMPAT_REASON = "verifier: no epitaxial stack for this emission wavelength";
    await page.route("**/api/compose/registry", async (route) => {
      const r = await route.fetch();
      const body = await r.json();
      body.compat = [...(body.compat || []), ...(body.materials || []).map((m) => ["material", m.kind, "structure", "edge_ridge", COMPAT_REASON])];
      await route.fulfill({ response: r, body: JSON.stringify(body) });
    });
    await page.goto(`${BASE}/#/overview`, { waitUntil: "load" });
    await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
    await page.reload({ waitUntil: "load" });
    await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
    await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 }).catch(() => {});
    await settle(page, 800);
    await page.click(`.ws-compose .kind-chip[data-axis="structure"]`);
    await page.waitForSelector(".cp-entry");
    await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 60000 });
    const greyed = await page.$$eval(".cp-entry[data-compat='no']", (els) => els.map((e) => { const b = e.querySelector(".cp-badge"); const w = e.querySelector(".cp-why"); return { badge: b ? getComputedStyle(b).display !== "none" && !b.hidden : false, why: !!w && !w.hidden && w.textContent.trim().length > 0 }; }));
    check("chip picker: greyed 'doesn't fit' entries show only the reason (no READY badge)", greyed.length > 0 && greyed.every((g) => !g.badge && g.why), JSON.stringify(greyed));
    const ridgeTip = await page.$eval('.cp-entry[data-kind="edge_ridge"]', (e) => ({ dis: e.getAttribute("aria-disabled"), title: e.title, why: e.querySelector(".cp-why")?.textContent || "" })).catch(() => null);
    check("registry compat pair greys edge_ridge with the declared reason as its tooltip and text", ridgeTip && ridgeTip.dis === null && ridgeTip.title.includes(COMPAT_REASON) && ridgeTip.why.includes("no epitaxial stack"), JSON.stringify(ridgeTip));
    await page.screenshot({ path: path.join(SHOTS, "finish-composer-chip-picker.png") });
    await page.keyboard.press("Escape");
    await page.waitForSelector(".cp-entry", { state: "detached", timeout: 5000 });
    // a failed run: the server answers 500 to the run job (mocked), the shelf shows the error plate
    mockedFailure = true;
    await page.route("**/api/compose/run", async (route) => { await route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ error: { kind: "engine", message: "The solver stopped: the Liouvillian did not converge (mocked failure for the capture).", suggestion: "Try the other solver or a coarser pulse." } }) }); });
    await page.click(".ws-compose .run-key");
    await page.waitForSelector(".ws-compose .shelf-alert .error-state", { timeout: 15000 });
    check("a failed run shows the error plate on the shelf with a way to retry", /did not converge/.test(await page.$eval(".ws-compose .shelf-alert", (e) => e.textContent)) && (await page.$$(".ws-compose .shelf-alert .btn")).length >= 1);
    await settle(page, 400);
    await page.screenshot({ path: path.join(SHOTS, "finish-composer-failed-run.png") });
    await page.unroute("**/api/compose/run");
    mockedFailure = false;
    // an invalid chain: a mocked validate answer with an error issue (fresh page, so the failed run above is not on the shelf)
    await page.goto(`${BASE}/#/overview`, { waitUntil: "load" });
    await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
    await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
    await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 }).catch(() => {});
    await settle(page, 800);
    await page.route("**/api/compose/validate", async (route) => { await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ok: false, issues: [{ level: "error", path: "structure.d_um", message: "pillar diameter 0.2 um is below the cutoff of the fundamental mode (mocked invalid chain for the capture)" }, { level: "warn", path: "drive.fwhm_ps", message: "pulse is longer than the cavity lifetime" }], resolved: {}, solver: null, eta_s: null, regime: "unknown" }) }); });
    await page.evaluate(() => { const e = document.querySelector('.ws-compose .mount-body[data-axis="structure"]'); e?.click(); });
    await page.waitForSelector(".ws-compose .sheet .pf-item input.fr-num", { timeout: 5000 });
    const dd = await page.$(".ws-compose .sheet .pf-item .fr-point input.fr-num");
    const dv = await dd.inputValue();
    await dd.fill(String(Number(dv || 1) * 1.05));
    await dd.press("Tab");
    await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "fail", null, { timeout: 8000 });
    const badPl = await page.$eval(".ws-compose .plaque", (e) => ({ line: e.classList.contains("plaque-line"), t: e.textContent, run: document.querySelector(".ws-compose .run-key").disabled }));
    check("an invalid chain: INVALID status line lists the reasons and RUN is disabled", badPl.line && /INVALID/.test(badPl.t) && /cutoff/.test(badPl.t) && badPl.run, badPl.t.slice(0, 60));
    const plaqueGrid = () => page.$eval(".ws-compose .plaque", (pl) => {
      const r = (sel) => pl.querySelector(sel)?.getBoundingClientRect();
      const box = pl.getBoundingClientRect(), word = r(".plaque-word span"), den = r(".plaque-denom .v"), reg = r(".plaque-reasons .plaque-kv");
      const ta = (sel) => getComputedStyle(pl.querySelector(sel)).textAlign;
      return { wordL: Math.round(word.left - box.left), solverR: Math.round(box.right - den.right), regL: Math.round(reg.left - box.left), wordTA: ta(".plaque-word"), regTA: ta(".plaque-reasons"), denomTA: ta(".plaque-denom"), w: Math.round(box.width) };
    });
    const gridOk = (g) => g.wordL < 48 && g.solverR <= 16 && g.regL <= 16 && g.wordTA !== "center" && g.regTA !== "center";
    const gInv = await plaqueGrid();
    check("INVALID status line: word left, solver right on the plaque grid, regime left-aligned", gridOk(gInv), JSON.stringify(gInv));
    await settle(page, 400);
    await page.screenshot({ path: path.join(SHOTS, "finish-composer-invalid-chain.png") });
    await page.unroute("**/api/compose/validate");

    // ---------------------------------------------------------------- screenshots (dark + light, desktop + phone)
    for (const theme of ["dark", "light"]) {
      for (const [w, hgt] of [[1440, 900], [390, 844]]) {
        await page.setViewportSize({ width: w, height: hgt });
        await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
        await page.evaluate((t) => { localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: t })); }, theme);
        await page.reload({ waitUntil: "load" });
        await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque"), null, { timeout: 60000 });
        await page.click(".ws-compose .run-key").catch(() => {});
        await waitRun(page).catch(() => {});
        await settle(page, 1200);
        if (theme === "dark" && w === 1440) {
          const gRes = await plaqueGrid();
          check("result plaque: word left, solver right, regime/estimate left-aligned (same grid as the status line)", gridOk(gRes) && Math.abs(gRes.solverR - gInv.solverR) <= 4 && Math.abs(gRes.regL - gInv.regL) <= 4, JSON.stringify(gRes));
          const un = await page.evaluate(() => ({
            sheet: [...document.querySelectorAll(".ws-compose .mv-u, .ws-compose .ro-unit")].map((e) => e.textContent),
            dot: !!document.querySelector('.ws-compose .ro-label .sym-dot, .ws-compose [data-readout="F_P_eff"] .sym-dot'),
            fp: document.querySelector('.ws-compose [data-readout="F_P_eff"] .ro-label')?.textContent || "",
            notes: [...document.querySelectorAll(".ws-compose .plaque .pi-t")].map((e) => e.textContent).join(" "),
          }));
          check("units: ueV -> µeV, no 'ueV'/'um' and no bare '1' unit in mounts or readouts", un.sheet.every((t) => !/^(ueV|um|um2|1)$/.test(t)) && un.sheet.some((t) => /µ/.test(t)), JSON.stringify(un.sheet));
          const v3u = await page.$$eval(".ws-compose .v3-readout-unit", (els) => els.map((e) => e.textContent));
          check("3D readouts: units are µm / µeV, no bare '1' unit", v3u.every((t) => !/^(ueV|um|um2|1)$/.test(t)), JSON.stringify(v3u));
          check("notation: F_P L is typeset (KaTeX, subscript P) in the tile label", await page.$eval('.ws-compose [data-readout="F_P_eff"] .ro-label', (e) => !!e.querySelector(".katex .msupsub")), un.fp);
          check("notation: phonon note reads Z² and ×Z (no 'Z^2', no ' x Z')", !/Z\^2| x Z/.test(un.notes) && (!un.notes || /Z²/.test(un.notes)), un.notes.slice(0, 120));
          await page.click(".ws-compose .mount-body[data-axis=\"material\"]", { force: true, timeout: 5000 }).catch((e) => console.log("click err", e.message.slice(0, 200)));
          await page.waitForSelector(".ws-compose .sheet .field-row", { timeout: 5000 }).catch(() => {});
          const su = await page.$$eval(".ws-compose .sheet .fr-unit, .ws-compose .sheet .pf-item .fr-body span:last-child", (els) => els.map((e) => e.textContent));
          check("units: the open sheet shows µeV / µm, never ueV or um", su.some((t) => t === "µeV") && su.every((t) => !/^(ueV|um|um2|1)$/.test(t)), JSON.stringify(su));
          await page.click(".ws-compose .mount-body[data-axis=\"material\"]", { force: true }).catch(() => {});
          await settle(page, 300);
        }
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
        if (w === 390) {
          const ovCulprits = overflow > 1 ? await page.evaluate(() => {
            const W = window.innerWidth, o = [];
            for (const e of document.querySelectorAll("body *")) { const r = e.getBoundingClientRect(); if (r.right > W + 1 && r.width > 0) o.push(`${e.tagName}.${String(e.className.baseVal ?? e.className).slice(0, 30)} ${Math.round(r.left)}-${Math.round(r.right)}`); }
            return o.slice(0, 8).join(" | ");
          }) : "";
          check(`phone width ${theme}: no horizontal page overflow`, overflow <= 1, `${overflow}px ${ovCulprits}`);
          check(`phone width ${theme}: document scrollWidth is exactly 390`, (await page.evaluate(() => document.scrollingElement.scrollWidth)) === 390);
          // R2: a parameter sheet carries ellipsised source lines with typeset math; KaTeX's absolutely positioned MathML twin used to escape the
          // overflow:hidden of those lines and widen the page (scrollWidth 622 at 390 px)
          await page.click(".ws-compose .mount-body[data-axis=\"material\"]", { force: true }).catch(() => {});
          await page.waitForSelector(".ws-compose .sheet .field-row", { timeout: 5000 }).catch(() => {});
          await settle(page, 400);
          const sheetSw = await page.evaluate(() => document.scrollingElement.scrollWidth);
          check(`phone width ${theme}: a parameter sheet open does not widen the page (scrollWidth 390)`, sheetSw === 390, `${sheetSw}`);
          await page.click(".ws-compose .mount-body[data-axis=\"material\"]", { force: true }).catch(() => {});
          await settle(page, 300);
          // R2 finish (FIN1): the mount footers ("Edit N fields", "k edited") never collide or leave their mount at 390
          const foots = await page.$$eval(".ws-compose .mount", (els) => els.map((m) => {
            const mr = m.getBoundingClientRect();
            const kids = [...m.querySelectorAll(".mount-foot > *")].map((k) => k.getBoundingClientRect());
            const hit = (a, b) => a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
            let overlap = false;
            for (let i = 0; i < kids.length; i++) for (let j = i + 1; j < kids.length; j++) if (hit(kids[i], kids[j])) overlap = true;
            return { overlap, out: kids.some((k) => k.right > mr.right + 1 || k.left < mr.left - 1), n: kids.length };
          }));
          check(`phone width ${theme}: the Composer mount footers do not collide or spill out of their mounts`, foots.length === 4 && foots.every((f) => !f.overlap && !f.out), JSON.stringify(foots));
          if (theme === "dark") {
            const grid = await page.$$eval(".ws-compose .mount-cell", (els) => els.map((e) => { const r = e.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top)]; }));
            check("phone: the chain is a 2 x 2 grid of mounts (no clipped scroller)", new Set(grid.map((g) => g[0])).size === 2 && new Set(grid.map((g) => g[1])).size === 2, JSON.stringify(grid));
            const beamD = await page.$eval(".ws-compose .beam", (e) => e.getAttribute("d"));
            check("phone: the beam is routed through both rows", (beamD.match(/L/g) || []).length >= 5, beamD);
            const hd = await page.evaluate(() => {
              const li = document.querySelectorAll(".board-steps li")[1];
              const bef = li ? getComputedStyle(li, "::before") : null;
              const a = document.querySelector(".start-row .start-btn:not([data-menu='tiers'])")?.getBoundingClientRect();
              const t = document.querySelector(".start-row #start-tiers, .start-row [data-menu='tiers'], .start-row .start-btn:last-child")?.getBoundingClientRect();
              return { dash: bef ? bef.display : "n/a", sameRow: !!(a && t) && Math.abs(a.top - t.top) < 6 };
            });
            check("phone header: step dashes hidden, Tiers menu on the 'Start from:' row", hd.dash === "none" && hd.sameRow, JSON.stringify(hd));
            const navLabels = await page.$$eval(".rail-label", (els) => els.filter((e) => e.offsetParent !== null && getComputedStyle(e).display !== "none").map((e) => e.textContent));
            check("phone: the bottom nav shows icons and only the active label", navLabels.length === 1 && /composer/i.test(navLabels[0]), navLabels.join(","));
            const navBoxes = await page.$$eval(".rail-item", (els) => els.map((e) => e.getBoundingClientRect()).map((r) => [r.left, r.right]));
            check("phone: bottom nav items do not overlap", navBoxes.every((b, i) => i === 0 || b[0] >= navBoxes[i - 1][1] - 1), "");
          }
        }
        if (w === 390) {
          // a full-page capture is as wide as the document, so a late overflow shows up as a wide PNG: assert the width again at capture time
          const culprit = await page.evaluate(() => {
            const W = window.innerWidth, o = [];
            for (const e of document.querySelectorAll("body *")) { const r = e.getBoundingClientRect(); if (r.right > W + 1 && r.width > 0) o.push(`${e.tagName}.${String(e.className.baseVal ?? e.className).slice(0, 30)} ${Math.round(r.left)}-${Math.round(r.right)}`); }
            return `${document.scrollingElement.scrollWidth}: ${o.slice(0, 6).join(" | ")}`;
          });
          check(`phone width ${theme}: scrollWidth is still 390 when the full-page screenshot is taken`, culprit.startsWith("390:"), culprit);
        }
        await page.screenshot({ path: path.join(SHOTS, `composer-${theme}-${w}.png`), fullPage: w === 390 });
      }
    }
    // ---------------------------------------------------------------- N2 (R2 tests): swap -> RUN -> swap -> RUN leaves no em dash on the shelf
    {
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.reload({ waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 });
      const state = () => page.$eval(".ws-compose .status-word", (e) => e.dataset.state);
      const shelf = () => page.$$eval(".ws-compose .readout", (els) => els.map((e) => [e.dataset.readout, e.dataset.state]));
      const pickKind = async (axis, kind) => {
        await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
        await page.waitForSelector(".cp-entry", { timeout: 15000 });
        await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
        const target = kind || (await page.$$eval(".cp-entry", (els, cur) => (els.find((e) => e.dataset.kind !== cur && e.getAttribute("aria-disabled") !== "true" && e.dataset.incompatible !== "true" && e.dataset.status !== "needs_physics") || {}).dataset?.kind,
          await page.$eval(`.ws-compose .kind-chip[data-axis="${axis}"]`, (e) => e.dataset.kind)));
        await page.click(`.cp-entry[data-kind="${target}"]`);
        await page.waitForFunction(([a, k]) => document.querySelector(`.ws-compose .kind-chip[data-axis="${a}"]`)?.dataset.kind === k, [axis, target], { timeout: 10000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
        return target;
      };
      for (const struct of ["planar_dbr", "sil_mesa"]) {
        try {
          await pickKind("structure", struct);
          await page.click(".ws-compose .run-key");
          await waitRun(page);
          const d1 = await pickKind("drive", null);
          const idle = await state();
          const emptyShelf = (await shelf()).every(([, st]) => st === "empty");
          check(`N2 ${struct}: after a swap the status line says Ready (not 'Result on shelf') over the emptied shelf`, idle === "idle" && emptyShelf, `${idle}; ${JSON.stringify(await shelf())}`);
          await page.click(".ws-compose .run-key");
          await waitRun(page);
          // read the shelf the moment the status says done: no retry, a short paint allowance only
          await page.waitForTimeout(300);
          const after = await shelf();
          const dashes = after.filter(([, st]) => st === "empty" || st === "pending").map(([k]) => k);
          check(`N2 ${struct} -> drive ${d1}: no KPI readout shows the empty dash after a finished RUN`, (await state()) === "done" && dashes.length === 0, `${await state()} ${dashes.join(",")}`);
        } catch (e) { check(`N2 ${struct}: swap, RUN, swap, RUN`, false, e.message.split("\n")[0]); }
      }
    }
    // ---------------------------------------------------------------- R2 F56: unavailable observables are explained, not dashed; a cw variant does not offer per-pulse ones
    {
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.reload({ waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 });
      const pick = async (axis, kind) => {
        await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
        await page.waitForSelector(".cp-entry", { timeout: 15000 });
        await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
        await page.click(`.cp-entry[data-kind="${kind}"]`);
        await page.waitForFunction(([a, k]) => document.querySelector(`.ws-compose .kind-chip[data-axis="${a}"]`)?.dataset.kind === k, [axis, kind], { timeout: 10000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      };
      const obsIds = async () => {
        await page.click(".ws-compose .rb-obs summary").catch(() => {});
        const ids = await page.$$eval(".ws-compose .rb-obs-list input[data-obs]", (els) => els.map((e) => e.dataset.obs));
        await page.click(".ws-compose .rb-obs summary").catch(() => {});
        return ids;
      };
      try {
        await pick("structure", "bulk_planar");
        await pick("drive", "above_band");
        await page.click(`.ws-compose .mount-body[data-axis="drive"]`);
        await page.waitForSelector('.ws-compose .sheet .pf-item[data-param="cw"] input[type=checkbox]', { timeout: 10000 });
        await page.click('.ws-compose .sheet .pf-item[data-param="cw"] .switch');
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
        await page.click('.ws-compose .seg[data-value="series"]');
        await page.waitForSelector(".ws-compose .rb-series .rb-path");
        const cwIds = await obsIds();
        check("F56 above_band with cw on: the series observable list offers no per-pulse observable but keeps the cw rates",
          !cwIds.some((i) => /^(hom_I|hom_V|B_first_lens|B_fibre|hom_vs_dt)(:|$)/.test(i)) && cwIds.includes("B_first_lens_Hz") && cwIds.includes("g2_0"), cwIds.slice(0, 12).join(","));
        await page.click('.ws-compose .seg[data-value="point"]');
        await page.click(".ws-compose .run-key");
        check("F56 above_band cw: RUN completes", (await waitRun(page)) === "done");
        const ro = await page.$$eval(".ws-compose .readout", (els) => els.filter((e) => ["hom_I", "B_first_lens"].includes(e.dataset.readout)).map((e) => [e.dataset.readout, e.dataset.state, e.textContent]));
        check("F56 cw readouts of the per-pulse KPIs show n/a with the stated reason, not an em dash",
          ro.length === 2 && ro.every(([, st, t]) => st === "nan" && /cw|continuous/i.test(t) && !/—/.test(t)), JSON.stringify(ro).slice(0, 300));
        await pick("drive", "electrical_pulsed");
        await page.click('.ws-compose .seg[data-value="series"]');
        await page.waitForSelector(".ws-compose .rb-series .rb-path");
        const epIds = await obsIds();
        check("F56 a pulsed drive offers hom_I and B_first_lens again", epIds.includes("hom_I") && epIds.includes("B_first_lens"), epIds.slice(0, 8).join(","));
        await page.click(".ws-compose .rb-obs summary");
        const gate = await page.$('.ws-compose .rb-obs-list input[data-obs="hom_I_gated"]');
        if (gate) await gate.check();
        await page.click(".ws-compose .rb-obs summary");
        await page.click(".ws-compose .run-key");
        check("F56 series of hom_I_gated with no gate completes", (await waitRun(page)) === "done");
        await page.waitForTimeout(600);
        const sub = await page.$eval('.ws-compose [data-chart="series"]', (e) => e.textContent).catch(() => "");
        check("F56 the series card says why hom_I_gated is unavailable (no HOM gate set), not a blank plot", !!gate && /no HOM gate set/.test(sub), sub.slice(0, 200));
      } catch (e) { check("F56 composer unavailable-reason checks ran", false, e.message.split("\n")[0]); }
    }
    // ---------------------------------------------------------------- R2 finish (FIN1): viewport height, material band view, incompatible chains, save truth
    {
      const sleep = (ms) => page.waitForTimeout(ms);
      const openComposer = async (w, hh, theme) => {
        await page.setViewportSize({ width: w, height: hh });
        await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
        await page.evaluate((t) => { localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: t })); }, theme || "dark");
        await page.reload({ waitUntil: "load" });
        await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 });
        await settle(page, 600);
      };
      const pickAny = async (axis, kind) => {
        await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
        await page.waitForSelector(`.cp-entry[data-kind="${kind}"]`, { timeout: 15000 });
        await sleep(300);
        await page.click(`.cp-entry[data-kind="${kind}"]`);
        await page.waitForFunction(([a, k]) => document.querySelector(`.ws-compose .kind-chip[data-axis="${a}"]`)?.dataset.kind === k, [axis, kind], { timeout: 10000 });
        await sleep(400);
      };
      // 1. the 3D viewport is tall enough at 1440x900 and 1280x720 (the column scrolls instead)
      for (const [w, hh] of [[1440, 900], [1280, 720]]) {
        await openComposer(w, hh);
        const vp = await page.$eval(".ws-compose .viewport-slot", (e) => { const r = e.getBoundingClientRect(); return { h: Math.round(r.height), w: Math.round(r.width) }; });
        check(`FIN1/FIN5 the Composer 3D viewport is >= 340 px tall at ${w}x${hh} (row clamp(400px, 44vh, 560px) so the mounts stay above the run bar)`, vp.h >= 340, JSON.stringify(vp));
        const scrolls = await page.$eval(".ws-compose .board-table", (e) => ({ sh: e.scrollHeight, ch: e.clientHeight, oy: getComputedStyle(e).overflowY }));
        check(`FIN1 at ${w}x${hh} the column scrolls (overflow auto) rather than squeezing the viewport`, scrolls.oy === "auto" || scrolls.oy === "scroll", JSON.stringify(scrolls));
      }
      // 2. the material band view: one panel per registry material, driven by the registry's own parameters
      await openComposer(1440, 900, "dark");
      await page.click('.ws-compose .vm-view[data-view="band"]');
      await page.waitForSelector(".ws-compose .band-panel", { timeout: 10000 });
      const bandHidden3d = await page.$eval(".ws-compose .viewport-slot", (e) => e.hidden || getComputedStyle(e).display === "none");
      check("FIN1 the Band toggle shows the band panel and hides the 3D slot", bandHidden3d);
      const bands = [];
      for (const m of reg.materials) {
        if (m.kind !== await page.$eval('.ws-compose .kind-chip[data-axis="material"]', (e) => e.dataset.kind)) await pickAny("material", m.kind);
        await page.waitForFunction((k) => document.querySelector(".ws-compose .band-panel")?.dataset.material === k, m.kind, { timeout: 10000 });
        const info = await page.$eval(".ws-compose .band-panel", (e) => ({ sig: e.dataset.sig, ex: Number(e.dataset.ex), lz: Number(e.dataset.lz), eg: Number(e.dataset.eg), dec: Number(e.dataset.dec), dev: Number(e.dataset.dev), flags: e.dataset.flags, paths: e.querySelectorAll("svg path").length, texts: [...e.querySelectorAll("svg text")].map((t) => t.textContent).join(" "), tags: e.querySelectorAll(".bp-facts .tag").length, math: e.querySelectorAll(".bp-facts .math").length, cap: e.querySelector(".bp-cap")?.textContent || "" }));
        const lam = m.params.find((q) => q.name === "lambda_nm").default;
        bands.push({ kind: m.kind, lam, ...info });
      }
      check(`FIN1 band view: a panel is drawn for each of the ${reg.materials.length} materials (curves, level labels, tagged facts)`, bands.length === reg.materials.length && bands.every((b) => b.paths >= 8 && /conduction band edge/.test(b.texts) && /valence band edge/.test(b.texts) && b.tags >= 4), JSON.stringify(bands.map((b) => [b.kind, b.paths, b.tags])));
      check("FIN1 band view: picking each material changes the panel (all signatures differ)", new Set(bands.map((b) => b.sig)).size === bands.length, bands.map((b) => b.sig).join(" ; "));
      check("FIN1 band view: the transition energy is hc/lambda of the registry value for every material", bands.every((b) => Math.abs(b.ex - 1239.84198 / b.lam) < 1e-3), JSON.stringify(bands.map((b) => [b.kind, b.ex])));
      check("FIN1 band view: the drawn well width is the registry l_z", bands.every((b) => { const m = reg.materials.find((q) => q.kind === b.kind); return Math.abs(b.lz - m.params.find((q) => q.name === "l_z_nm").default) < 1e-9; }));
      // BAND: the barrier heights are literature numbers from the registry's band block, each tagged on the picture; no CONF_FRAC / BARRIER_FRAC [A] guess is left
      check("BAND band view: no assumed-fraction note is left; every offset label on the picture carries its literature tag", bands.every((b) => !/of E_X: the registry has no band offsets/.test(b.texts) && /ΔEc [=≈] [\d.,]+ meV \[(V|DR|E)\]/.test(b.texts) && /ΔEv [=≈] [\d.,]+ meV \[(V|DR|E)\]/.test(b.texts) && /Eg,barrier = [\d.]+ eV \[(V|DR|E)\]/.test(b.texts) && /Eg,dot = [\d.]+ eV \[(V|DR|E)\]/.test(b.texts)), JSON.stringify(bands.map((b) => [b.kind, b.texts.slice(-160)])));
      const bandOf = (k) => (reg.materials.find((q) => q.kind === k) || {}).band;
      check("BAND band view: the drawn E_g,dot, dE_c and dE_v are the registry band numbers (in-dot for InAs/GaAs: 0.85 eV, 220 meV; GaAs/AlGaAs: 1.519 eV, 175 meV)", (() => { const a = bands.find((b) => b.kind === "inas_gaas_sk"), g = bands.find((b) => b.kind === "gaas_algaas_droplet"); return a && g && Math.abs(a.eg - 0.85) < 1e-3 && Math.abs(a.dev - 220) < 0.1 && Math.abs(a.dec - 450) < 1.5 && Math.abs(g.eg - 1.519) < 1e-3 && Math.abs(g.dev - 175) < 0.1 && Math.abs(g.dec - 279) < 0.5; })(), JSON.stringify(bands.filter((b) => ["inas_gaas_sk", "gaas_algaas_droplet"].includes(b.kind)).map((b) => [b.kind, b.eg, b.dec, b.dev])));
      check("BAND band view: every material's drawn offsets close the barrier gap (E_g,dot + dE_c + dE_v = E_g,barrier within 0.5 meV)", bands.every((b) => { const bb = bandOf(b.kind); return bb && Math.abs(b.eg * 1000 + b.dec + b.dev - bb.Eg_barrier.value * 1000) < 0.5; }));
      check("BAND band view: flags drawn (polar tilt note on gan_aln and ingan_gan, type-II note on inp_gainp_red, broken hard wall on cspbbr3_colloidal, none elsewhere)", bands.every((b) => { const bb = bandOf(b.kind); const f = new Set((b.flags || "").split(",").filter(Boolean)); const want = Object.keys(bb.flags).filter((k) => bb.flags[k]); return want.length === f.size && want.every((k) => f.has(k)) && (!bb.flags.polar || /tilted dot/.test(b.texts)) && (!bb.flags.type2_risk || /weak hole confinement \(type-II risk\)/.test(b.texts)) && (!bb.flags.hard_wall || /effectively infinite/.test(b.texts)); }), JSON.stringify(bands.map((b) => [b.kind, b.flags])));
      check("BAND band view: caption names the sources, says exactly when some [V] values are not yet re-checked (and when some were checked), and symbols are typeset (KaTeX in the facts)", bands.every((b) => /Sources:/.test(b.cap) && /not yet re-checked/.test(b.cap) === JSON.stringify(bandOf(b.kind)).includes('"checked":false') && /checked against the source tables/.test(b.cap) === JSON.stringify(bandOf(b.kind)).includes('"checked":true') && b.math >= 5), JSON.stringify(bands.map((b) => [b.kind, b.math])));
      for (const theme of ["dark", "light"]) {
        await openComposer(1440, 900, theme);
        await page.click('.ws-compose .vm-view[data-view="band"]');
        await page.waitForSelector(".ws-compose .band-panel", { timeout: 10000 });
        await settle(page, 400);
        await page.screenshot({ path: path.join(SHOTS, `composer-band-${theme}-1440.png`) });
      }
      await openComposer(390, 844, "dark");
      await page.click('.ws-compose .vm-view[data-view="band"]');
      await page.waitForSelector(".ws-compose .band-panel", { timeout: 10000 });
      await settle(page, 400);
      check("FIN1 band view at 390: no horizontal page overflow", (await page.evaluate(() => document.scrollingElement.scrollWidth)) === 390);
      await page.screenshot({ path: path.join(SHOTS, "composer-band-dark-390.png"), fullPage: true });

      // 3. an incompatible chain: INCOMPATIBLE plaque + run bar, RUN disabled, the picker greys but allows the pick, the fallback plate stays inside
      await openComposer(1440, 900, "dark");
      const real = (reg.compat || []).find((c) => c.material === "cdse_znse" && c.structure === "edge_ridge");
      check("FIN1 the server declares edge_ridge + cdse_znse incompatible, with a reason", !!real && real.reason.length > 20, JSON.stringify(real));
      await pickAny("material", "cdse_znse");
      await page.click('.ws-compose .kind-chip[data-axis="structure"]');
      await page.waitForSelector('.cp-entry[data-kind="edge_ridge"]', { timeout: 15000 });
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
      const grey = await page.$eval('.cp-entry[data-kind="edge_ridge"]', (e) => ({ compat: e.dataset.compat, dis: e.getAttribute("aria-disabled"), incompat: e.dataset.incompatible, desc: document.getElementById(e.getAttribute("aria-describedby") || "")?.textContent || "", title: e.title, op: Number(getComputedStyle(e).opacity) }));
      check("FIN1 the chip picker greys edge_ridge next to cdse_znse with the reason in its tooltip", grey.compat === "no" && grey.dis === null && grey.incompat === "true" && grey.desc.length > 10 && grey.op < 0.9 && !!real && grey.title.includes(real.reason.slice(0, 30)), JSON.stringify(grey));
      await page.click('.cp-entry[data-kind="edge_ridge"]');   // no force: a greyed-but-selectable entry is not aria-disabled, so a plain click works
      const picked = await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="structure"]')?.dataset.kind === "edge_ridge", null, { timeout: 10000 }).then(() => true).catch(() => false);
      check("FIN1 a greyed incompatible entry stays selectable", picked);
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.incompatible === "true", null, { timeout: 15000 }).catch(() => {});
      await sleep(900);
      const inc = await page.evaluate(() => ({
        word: document.querySelector(".ws-compose .plaque .plaque-word")?.textContent.trim(),
        status: document.querySelector(".ws-compose .plaque")?.dataset.status,
        disabled: document.querySelector(".ws-compose .run-key")?.disabled,
        eta: document.querySelector(".ws-compose .run-eta")?.textContent,
        tip: document.querySelector(".ws-compose .run-key")?.title,
        issue: [...document.querySelectorAll(".ws-compose .plaque-issues .pi-t")].map((e) => e.textContent).join(" | "),
      }));
      check("FIN1 incompatible chain: the plaque says INCOMPATIBLE and fails", inc.word === "INCOMPATIBLE" && inc.status === "fail", JSON.stringify(inc));
      check("FIN1 incompatible chain: RUN is disabled and the run bar says INCOMPATIBLE with the reason", inc.disabled === true && /^INCOMPATIBLE: /.test(inc.eta || "") && !!real && (inc.eta || "").includes(real.reason.slice(15, 45)) && /INCOMPATIBLE/.test(inc.tip || ""), JSON.stringify(inc));
      check("FIN1 incompatible chain: the plaque lists the reason", !!real && inc.issue.includes(real.reason.slice(15, 45)), inc.issue);
      const vApi = await (await fetch(`${BASE}/api/compose/validate`, { method: "POST", headers: { "content-type": "application/json", "X-FSIM-Studio": "1" }, body: JSON.stringify({ spec: { schema: "fsim-composed/1", solver: "auto", T_K: 4.2, drive: { kind: reg.drives[0].kind, params: {} }, material: { kind: "cdse_znse", params: {} }, structure: { kind: "edge_ridge", params: {} }, setup: { kind: reg.setups[0].kind, params: {} } } }) })).json();
      check("FIN1 the server API reports the incompatible pair as ok:false with an error issue", vApi.ok === false && vApi.issues.some((i) => i.level === "error" && /incompatible/.test(i.message)), JSON.stringify(vApi.issues).slice(0, 200));
      const fb = await page.evaluate(() => {
        const slot = document.querySelector(".ws-compose .viewport-slot");
        const chain = document.querySelector(".ws-compose .chain");
        const ph = slot.querySelector(".vp-placeholder");
        const sr = slot.getBoundingClientRect(), cr = chain.getBoundingClientRect();
        const links = ph ? [...ph.querySelectorAll(".vp-link")].map((l) => l.getBoundingClientRect()) : [];
        return { ph: !!ph, slotBottom: Math.round(sr.bottom), chainTop: Math.round(cr.top), linksIn: links.every((l) => l.left >= sr.left - 1 && l.right <= sr.right + 1), phOverflowY: ph ? getComputedStyle(ph).overflowY : "" };
      });
      check("FIN1 the 2D fallback plate stays inside the viewport box and above the mount row", !fb.ph || (fb.linksIn && fb.slotBottom <= fb.chainTop), JSON.stringify(fb));
      await page.screenshot({ path: path.join(SHOTS, "composer-incompatible-dark-1440.png") });
      await openComposer(390, 844, "dark");
      await pickAny("material", "cdse_znse");
      await pickAny("structure", "edge_ridge");
      await sleep(900);
      const incPhone = await page.evaluate(() => ({ sw: document.scrollingElement.scrollWidth, word: document.querySelector(".ws-compose .plaque .plaque-word")?.textContent.trim() }));
      check("FIN1 incompatible chain at 390: INCOMPATIBLE shows and the page does not overflow", incPhone.word === "INCOMPATIBLE" && incPhone.sw === 390, JSON.stringify(incPhone));
      await page.screenshot({ path: path.join(SHOTS, "composer-incompatible-dark-390.png"), fullPage: true });

      // 4. state truth after Save: no 'Result on shelf' over empty readouts, a short wrapped toast, the last run stored with the design
      runPut = null; savedGet = null;
      const saveCard = async () => {
        putBody = null;
        await page.click(".ws-compose .bh-save");
        await page.waitForSelector(".save-form");
        await page.fill(".save-name", "composer-verify-card");
        await page.waitForTimeout(150);
        await page.click(".save-go");
        await page.waitForSelector(".toasts .toast", { timeout: 8000 });
        return page.$eval(".toasts .toast:last-child", (e) => { const m = e.querySelector(".toast-msg"); const r = e.getBoundingClientRect(); return { text: m.textContent, title: e.title, wrap: getComputedStyle(m).overflowWrap, fits: m.scrollWidth <= m.clientWidth + 1, inView: r.left >= 0 && r.right <= window.innerWidth + 1 }; });
      };
      // 4a. saved with no run on the shelf
      await openComposer(1440, 900, "dark");
      const t1 = await saveCard();
      check("FIN1 Saved toast without a run: a short name, no path, says the run was not saved", /saved/i.test(t1.text) && /run not saved/.test(t1.text) && !/[\\/]|\.yaml|\.tmp/.test(t1.text) && t1.text.length < 90, JSON.stringify(t1));
      check("FIN1 Saved toast wraps (overflow-wrap) and fits its box; the path is only a tooltip", t1.wrap === "anywhere" && t1.fits && t1.inView && /mock\.yaml/.test(t1.title), JSON.stringify(t1));
      await page.waitForFunction(() => location.hash.startsWith("#/compose/"), null, { timeout: 8000 }).catch(() => {});
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 30000 });
      await sleep(900);
      const empty = await page.evaluate(() => ({ word: document.querySelector(".ws-compose .status-word")?.textContent.trim(), state: document.querySelector(".ws-compose .status-word")?.dataset.state, ro: [...document.querySelectorAll(".ws-compose .readout")].map((e) => e.dataset.state) }));
      check("FIN1 after Save with no run the status reads Ready, never 'Result on shelf', over empty readouts", /Ready/.test(empty.word) && empty.state === "idle" && empty.ro.every((x) => x === "empty"), JSON.stringify(empty));
      // 4b. a run on the shelf, then Save: the run goes with the design
      await openComposer(1440, 900, "dark");
      await page.click('.ws-compose .seg[data-value="point"]');
      await page.click(".ws-compose .run-key");
      check("FIN1 point RUN before the save completes", (await waitRun(page)) === "done");
      runPut = null;
      const t2 = await saveCard();
      check("FIN1 Saved toast with a run: names the spec hash, no path, wraps", /saved with its last run/i.test(t2.text) && /0123456789ab/.test(t2.text) && !/[\\/]|\.yaml/.test(t2.text) && t2.wrap === "anywhere" && t2.fits, JSON.stringify(t2));
      check("FIN1 Save stores the last run (a result object with scalars) and the spec", !!runPut && !!runPut.run?.scalars && runPut.spec?.schema === "fsim-composed/1", JSON.stringify(Object.keys(runPut || {})));
      // 4c. reopening the saved design shows that run as a saved result with its spec hash
      savedGet = { name: "composer-verify-card", run: runPut.run, spec_hash: "0123456789ab", saved_at: "2026-10-13T12:00:00", matches: true };
      await page.goto(`${BASE}/#/overview`, { waitUntil: "load" });
      await page.goto(`${BASE}/#/compose/composer-verify-card`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 30000 });
      await sleep(1200);
      const reo = await page.evaluate(() => ({ word: document.querySelector(".ws-compose .status-word")?.textContent.trim(), state: document.querySelector(".ws-compose .status-word")?.dataset.state, hash: document.querySelector(".ws-compose .saved-hash")?.textContent || "", ro: [...document.querySelectorAll(".ws-compose .readout")].map((e) => e.dataset.state) }));
      check("FIN1 reloading the saved design shows its run, marked 'Saved result' with the spec hash", /Saved result/.test(reo.word) && reo.state === "saved" && /0123456789ab/.test(reo.hash) && reo.ro.some((x) => x === "value"), JSON.stringify(reo));
      await page.screenshot({ path: path.join(SHOTS, "composer-saved-result-dark-1440.png") });
      savedGet = { name: "composer-verify-card", run: runPut.run, spec_hash: "ffffffffffff", matches: false };
      await page.goto(`${BASE}/#/overview`, { waitUntil: "load" });
      await page.goto(`${BASE}/#/compose/composer-verify-card`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 30000 });
      await sleep(900);
      const stale = await page.evaluate(() => ({ state: document.querySelector(".ws-compose .status-word")?.dataset.state, hash: !!document.querySelector(".ws-compose .saved-hash"), ro: [...document.querySelectorAll(".ws-compose .readout")].map((e) => e.dataset.state) }));
      check("FIN1 a stored run whose spec hash no longer matches the design is not shown", stale.state === "idle" && !stale.hash && stale.ro.every((x) => x === "empty"), JSON.stringify(stale));
    }
    check("screenshots written (dark + light, 1440x900 and 390x844)", ["dark", "light"].every((t) => [1440, 390].every((w) => fs.existsSync(path.join(SHOTS, `composer-${t}-${w}.png`)))));
    // ---------------------------------------------------------------- R2 finish (FIN5): mounts above the run bar, no gap, opaque chip sheet
    {
      const sleep = (ms) => page.waitForTimeout(ms);
      const open5 = async (w, hh, theme) => {
        await page.setViewportSize({ width: w, height: hh });
        await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
        await page.evaluate((t) => { localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: t })); }, theme || "dark");
        await page.reload({ waitUntil: "load" });
        await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 });
        await sleep(900);
      };
      const pick5 = async (axis, kind) => {
        await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
        await page.waitForSelector(`.cp-entry[data-kind="${kind}"]`, { timeout: 15000 });
        await sleep(300);
        await page.click(`.cp-entry[data-kind="${kind}"]`);
        await page.waitForFunction(([a, k]) => document.querySelector(`.ws-compose .kind-chip[data-axis="${a}"]`)?.dataset.kind === k, [axis, kind], { timeout: 10000 });
        await sleep(500);
      };
      // the mount header and the first two fields of every mount sit above the run bar, with the column scrolled to the top
      const mountsAboveRunbar = () => page.evaluate(() => {
        const rb = document.querySelector(".ws-compose .runbar").getBoundingClientRect();
        const bt = document.querySelector(".ws-compose .board-table");
        const out = [];
        for (const m of document.querySelectorAll(".ws-compose .mount")) {
          const head = m.querySelector(".mount-head").getBoundingClientRect();
          const mv = [...m.querySelectorAll(".mv")].slice(0, 2).map((e) => e.getBoundingClientRect());
          out.push({ axis: m.dataset.axis, n: mv.length, headOk: head.top >= 48 && head.bottom <= rb.top, fieldsOk: mv.length === 2 && mv.every((r) => r.bottom <= rb.top - 1), lastBottom: Math.round(mv.length ? mv[mv.length - 1].bottom : head.bottom), runbarTop: Math.round(rb.top), scroll: bt.scrollTop });
        }
        return out;
      });
      await open5(1440, 900, "dark");
      await page.evaluate(() => { document.querySelector(".ws-compose .board-table").scrollTop = 0; });
      await sleep(200);
      const mA = await mountsAboveRunbar();
      check("FIN5 1440x900: every mount's header and first two fields are above the run bar (valid chain)", mA.length === 4 && mA.every((x) => x.headOk && x.fieldsOk), JSON.stringify(mA));
      await page.screenshot({ path: path.join(SHOTS, "composer-fin5-dark-1440.png") });
      // the incompatible chain (the one with the fallback plate) keeps its mount row too: not a 10 px sliver
      await pick5("material", "cdse_znse");
      await pick5("structure", "edge_ridge");
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.incompatible === "true", null, { timeout: 15000 }).catch(() => {});
      await sleep(900);
      await page.evaluate(() => { document.querySelector(".ws-compose .board-table").scrollTop = 0; });
      const mB = await mountsAboveRunbar();
      check("FIN5 1440x900: the incompatible chain keeps every mount header and first two fields above the run bar", mB.length === 4 && mB.every((x) => x.headOk && x.fieldsOk), JSON.stringify(mB));
      const visH = await page.evaluate(() => { const rb = document.querySelector(".ws-compose .runbar").getBoundingClientRect(); const c = document.querySelector(".ws-compose .chain").getBoundingClientRect(); return Math.round(Math.min(rb.top, c.bottom) - c.top); });
      check("FIN5 1440x900: the mount row shows at least 140 px above the run bar (was a 10 px sliver)", visH >= 140, `${visH}`);
      await page.screenshot({ path: path.join(SHOTS, "composer-fin5-incompatible-dark-1440.png") });
      // a tall window: spare height goes below the content, not into an empty band above the Temperature panel
      await open5(1440, 900, "dark");
      const h900 = await page.$eval(".ws-compose .temp-plate", (e) => Math.round(e.getBoundingClientRect().height));
      await page.setViewportSize({ width: 1440, height: 1600 });
      await sleep(900);
      const tall = await page.evaluate(() => {
        const t = document.querySelector(".ws-compose .temp-plate").getBoundingClientRect();
        const kids = [...document.querySelector(".ws-compose .board-table").children].filter((e) => e !== document.querySelector(".ws-compose .temp-plate") && e.getBoundingClientRect().height > 0);
        const above = Math.max(...kids.map((e) => e.getBoundingClientRect().bottom).filter((b) => b <= t.top + 1));
        return { gap: Math.round(t.top - above), h: Math.round(t.height) };
      });
      check("FIN5 1440x1600 (finished-run view height): no empty gap above the Temperature panel (<= 40 px) and the panel keeps its height", tall.gap <= 40 && Math.abs(tall.h - h900) <= 2, JSON.stringify({ ...tall, h900 }));
      await page.setViewportSize({ width: 1440, height: 900 });
      // the chip-picker sheet is opaque in dark and light from the first frame (nothing of the scene or the mount labels shows through)
      for (const theme of ["dark", "light"]) {
        await open5(1440, 900, theme);
        await page.click('.ws-compose .kind-chip[data-axis="drive"]');
        await page.waitForSelector(".cp-pop .cp-entry", { timeout: 15000 });
        await sleep(120);   // inside the old 160 ms fade
        const op = await page.evaluate(() => {
          const opaque = (c) => { if (!c || c === "transparent") return false; const m = c.match(/^rgba?\(([^)]*)\)$/); if (!m) return !/ \/ /.test(c); const p = m[1].split(/[ ,\/]+/).filter(Boolean); return p.length < 4 || Number(p[3]) === 1; };
          const pop = document.querySelector(".cp-pop"), cs = getComputedStyle(pop);
          const ent = [...pop.querySelectorAll(".cp-entry")];
          return { opacity: Number(cs.opacity), anim: cs.animationName, bg: cs.backgroundColor, popOpaque: opaque(cs.backgroundColor), entriesOpaque: ent.every((e) => opaque(getComputedStyle(e).backgroundColor)), n: ent.length };
        });
        check(`FIN5 chip picker sheet is opaque in ${theme} (opacity 1, no fade, solid sheet and card backgrounds)`, op.opacity === 1 && op.anim === "none" && op.popOpaque && op.entriesOpaque && op.n > 3, JSON.stringify(op));
        if (theme === "light") await page.screenshot({ path: path.join(SHOTS, "composer-fin5-picker-light-1440.png") });
        await page.keyboard.press("Escape");
        await sleep(200);
      }
    }

    // ---------------------------------------------------------------- R2 finish (FIN6): tall-run layout, HOM axis, stale paper notice
    {
      const sleep = (ms) => page.waitForTimeout(ms);
      const open6 = async (w, hh, theme, seed) => {
        await page.setViewportSize({ width: w, height: hh });
        await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
        await page.evaluate(([t, sd]) => {
          localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: t }));
          if (sd) sessionStorage.setItem("fsim-studio:compose-seed", JSON.stringify(sd)); else sessionStorage.removeItem("fsim-studio:compose-seed");
        }, [theme || "dark", seed || null]);
        await page.reload({ waitUntil: "load" });
        await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
        await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 });
        await sleep(900);
      };
      const run6 = async () => {
        await page.waitForFunction(() => !document.querySelector(".ws-compose .run-key")?.disabled, null, { timeout: 30000 });
        await page.click(".ws-compose .run-key");
        const stt = await waitRun(page);
        await page.waitForFunction(() => document.querySelector('.ws-compose [data-chart="hom"] .chart-plot .main-svg'), null, { timeout: 30000 }).catch(() => {});
        await sleep(1200);
        return stt;
      };
      const bands = () => page.evaluate(() => {
        const r = (e) => e.getBoundingClientRect();
        const bt = document.querySelector(".ws-compose .board-table"), rb = document.querySelector(".ws-compose .runbar");
        const tp = document.querySelector(".ws-compose .temp-plate");
        const shelf = document.querySelector(".ws-compose .shelf");
        const kids = [...shelf.children].filter((e) => r(e).height > 0);
        const lastShelf = Math.max(...kids.map((e) => r(e).bottom));
        const hom = document.querySelector('.ws-compose [data-chart="hom"]');
        return { leftBand: Math.round(r(rb).top - r(tp).bottom), rightBand: Math.round(r(shelf).bottom - lastShelf),
          homSpans: !!hom.closest(".hom-row") && r(hom).width > r(shelf).width * 1.5, homInShelf: !!hom.closest(".shelf"),
          boardBottom: Math.round(r(document.querySelector(".ws-compose .board")).bottom) };
      });
      const homAxis = () => page.$eval('.ws-compose [data-chart="hom"] .chart-plot', (gd) => ({ range: gd.layout?.yaxis?.range, ymax: Math.max(...(gd.data?.[0]?.y || []).filter((v) => typeof v === "number")) }));
      for (const theme of ["dark", "light"]) {
        await open6(1440, 1600, theme);
        const stt = await run6();
        const b = await bands();
        check(`FIN6 1440x1600 ${theme} after a real run: no empty band taller than 200 px in the left column (temperature plate to run bar) or the right column (below the last card)`, stt === "done" && b.leftBand <= 200 && b.rightBand <= 200 && b.rightBand >= 0, JSON.stringify(b));
        check(`FIN6 1440x1600 ${theme}: the HOM chart spans both columns below the two-column area`, b.homSpans && !b.homInShelf, JSON.stringify(b));
        if (theme === "dark") {
          const ax = await homAxis();
          check("FIN6 the HOM chart y axis is 0 to 1.05 when the data stay at or below 1 (0.90 does not read as 1)", ax.ymax <= 1.05 && ax.range && ax.range[0] === 0 && Math.abs(ax.range[1] - 1.05) < 1e-9, JSON.stringify(ax));
        }
        await page.screenshot({ path: path.join(SHOTS, `composer-fin6-run-${theme}-1440.png`) });
      }
      // below the tall breakpoint the HOM card goes back to the shelf
      await page.setViewportSize({ width: 1440, height: 900 });
      await sleep(600);
      const back = await bands().catch(() => ({}));
      check("FIN6 1440x900: the HOM chart is back in the shelf (columns scroll on their own)", back.homInShelf === true && back.homSpans === false, JSON.stringify(back));
      // phone
      await open6(390, 844, "dark");
      await run6();
      const ph = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, inShelf: !!document.querySelector('.ws-compose .shelf [data-chart="hom"]') }));
      check("FIN6 390: no horizontal scroll after a run and the HOM chart stays in the shelf", ph.sw <= 391 && ph.inShelf, JSON.stringify(ph));
      await page.screenshot({ path: path.join(SHOTS, "composer-fin6-run-dark-390.png"), fullPage: true });
      // stale "from paper" notice: stays while a mount still comes from the paper, goes once every mount has been swapped away
      const exs = await (await fetch(`${BASE}/api/compose/examples`)).json();
      const ex = exs.find((e) => e.name === "example-pillar-resonant") || exs[0];
      const seed = { paper: "fin6-paper", item: "fin6-item", note: "ranged inputs collapsed to their central values", collapsed: [], design: { composed: ex.design.composed } };
      await open6(1440, 900, "dark", seed);
      const seedShown = () => page.$$eval(".ws-compose .compose-seed", (e) => e.length);
      const n0 = await seedShown();
      check("FIN6 a paper-seeded Composer shows the 'from paper' notice", n0 === 1, `${n0}`);
      const pickNew = async (axis) => {
        const cur = await page.$eval(`.ws-compose .kind-chip[data-axis="${axis}"]`, (e) => e.dataset.kind);
        await page.click(`.ws-compose .kind-chip[data-axis="${axis}"]`);
        await page.waitForSelector(".cp-pop .cp-entry", { timeout: 15000 });
        await sleep(300);
        const kind = await page.$$eval(".cp-pop .cp-entry", (els, c) => (els.find((e) => e.dataset.kind !== c && e.dataset.status !== "needs_physics") || {}).dataset?.kind, cur);
        await page.click(`.cp-entry[data-kind="${kind}"]`);
        await page.waitForFunction(([a, k]) => document.querySelector(`.ws-compose .kind-chip[data-axis="${a}"]`)?.dataset.kind === k, [axis, kind], { timeout: 10000 });
        await sleep(500);
      };
      await pickNew("drive");
      const n1 = await seedShown();
      check("FIN6 the notice stays while two swappable mounts still come from the paper", n1 === 1, `${n1}`);
      await pickNew("material");
      check("FIN6 the notice stays while one swappable mount still comes from the paper", (await seedShown()) === 1);
      await pickNew("structure");   // the setup axis has one registry kind: it cannot be swapped and does not count
      const n2 = await seedShown();
      check("FIN6 the notice is gone once every swappable mount (drive, dot material, structure) has been swapped away from the paper chain", n2 === 0, `${n2}`);
      await page.screenshot({ path: path.join(SHOTS, "composer-fin6-seed-cleared-dark-1440.png") });
    }

    // ---------------------------------------------------------------- PULSEEND: pulse-end occupation panel
    {
      const PE = '.ws-compose [data-role="pulse-end"]';
      const peState = () => page.$eval(PE, (e) => e.dataset.state).catch(() => null);
      const peNum = () => page.$eval(`${PE} [data-role="pe-number"]`, (e) => e.textContent.trim()).catch(() => null);
      const peCompute = async () => {
        await page.click(`${PE} [data-role="pe-compute"]`);
        await page.waitForFunction((sel) => { const e = document.querySelector(sel); return e && ["done", "error"].includes(e.dataset.state); }, PE, { timeout: 180000 });
      };
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.evaluate(() => { localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: "dark" })); });
      await page.reload({ waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      const shown0 = await page.$eval(PE, (e) => !e.hidden && getComputedStyle(e).display !== "none").catch(() => false);
      check("PULSEEND the pulse-end panel is shown for a pulsed drive (default stack), with both switches on and a Compute button",
        shown0 && (await page.$$eval(`${PE} input[role="switch"]`, (els) => els.map((e) => e.checked))).join() === "true,true" && !!(await page.$(`${PE} [data-role="pe-compute"]`)));
      await peCompute();
      const n1 = await peNum();
      const vis = await page.$eval(PE, (e) => ({ math: e.querySelectorAll(".pe-out .math").length, txt: e.textContent }));
      check("PULSEEND Compute shows a 3-decimal number, typeset rho_XX through KaTeX, with the ground-state / end-of-window caption",
        /^\d\.\d{3}$/.test(n1 || "") && vis.math >= 1 && /ground state/.test(vis.txt) && /end of the pulse window/.test(vis.txt) && /not the steady-state/.test(vis.txt), `${n1} math=${vis.math}`);
      check("PULSEEND the visible text names no code path, file or function", !/\.py\b|\.yaml\b|fsim_core|api_compose|name\(\)|polaron/i.test(vis.txt), vis.txt.slice(0, 120));
      await page.click(`${PE} [data-role="pe-phonons"]`);
      check("PULSEEND toggling a switch after a compute marks the number stale", (await peState()) === "stale" && !!(await page.$(`${PE} [data-role="pe-stale"]`)), String(await peState()));
      await peCompute();
      const n2 = await peNum();
      check("PULSEEND the switch is honoured: phonons off gives a fresh number and clears the stale mark", (await peState()) === "done" && n2 !== null && !(await page.$(`${PE} [data-role="pe-stale"]`)), `${n1} -> ${n2}`);
      await page.click(`${PE} [data-role="pe-radiative"]`);
      await peCompute();
      const n3 = await peNum();
      check("PULSEEND radiative decay off raises the pulse-end occupation (no decay during the window)", n3 !== null && parseFloat(n3) > parseFloat(n1), `${n1} -> ${n3}`);
      for (const theme of ["dark", "light"]) {
        for (const [w, hgt] of [[1440, 900], [390, 844]]) {
          await page.setViewportSize({ width: w, height: hgt });
          await page.evaluate((t) => { localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: t })); }, theme);
          await page.reload({ waitUntil: "load" });
          await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
          await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
          await page.waitForSelector(PE, { state: "visible", timeout: 20000 });
          await peCompute();
          await page.$eval(PE, (e) => e.scrollIntoView({ block: "center" }));
          await settle(page, 700);
          const geo = await page.$eval(PE, (e) => { const r = e.getBoundingClientRect(); return { w: r.width, r: r.right, over: document.documentElement.scrollWidth > innerWidth + 1 }; });
          check(`PULSEEND ${theme} ${w}: the panel fits the width, no horizontal page scroll`, geo.r <= w + 1 && !geo.over, JSON.stringify(geo));
          await page.screenshot({ path: path.join(SHOTS, `composer-pulseend-${theme}-${w}.png`) });
        }
      }
      // a CW drive hides the panel
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.click('.ws-compose .kind-chip[data-axis="drive"]');
      await page.waitForSelector(".cp-entry", { timeout: 15000 });
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
      const cwEntry = await page.$('.cp-entry[data-kind="cw_resonant"]:not([aria-disabled="true"]):not([data-incompatible="true"])');
      if (cwEntry) {
        await cwEntry.click();
        await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === "cw_resonant", null, { timeout: 10000 });
        await settle(page, 400);
        check("PULSEEND the panel is hidden for a CW drive", (await page.$eval(PE, (e) => e.hidden)) === true);
      } else check("PULSEEND the panel is hidden for a CW drive", false, "cw_resonant not selectable on the default stack");
      // Papers -> "Open optimum in Composer" (karli2022 inversion_theory): switches preset from the item, number == the paper card's model value
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`${BASE}/#/papers/karli2022`, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#workspace .pp-reproduce", { timeout: 20000 });
      await page.waitForSelector('#workspace[data-ready="1"]', { timeout: 30000 });
      await page.locator("#pp-reproduce").click();
      await page.waitForSelector('#workspace .pp-main[data-state="done"]', { timeout: 600000 });
      const row = '.pp-table tbody tr[data-item="inversion_theory"]';
      const modelTxt = await page.$eval(`${row} td.pp-model .pp-val .pp-num`, (e) => e.textContent.trim());
      await page.click(`${row} [data-role="open-optimum"]`);
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await page.waitForSelector(`${PE} [data-role="pe-preset"]:not([hidden])`, { timeout: 30000 });
      const sw = await page.$$eval(`${PE} input[role="switch"]`, (els) => els.map((e) => e.checked));
      const presetTxt = await page.$eval(`${PE} [data-role="pe-preset"]`, (e) => e.textContent);
      check("PULSEEND Open optimum in Composer (karli2022 inversion_theory) presets phonons off and radiative decay off and says so", sw.join() === "false,false" && /paper/i.test(presetTxt), `${sw.join()} | ${presetTxt}`);
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      await peCompute();
      const nOpt = await peNum();
      check("PULSEEND that number equals the model value of the paper card shown in the Papers workspace to 3 decimals", nOpt !== null && Math.abs(parseFloat(nOpt) - parseFloat(modelTxt)) < 5e-4 + 1e-9, `composer ${nOpt}, papers ${modelTxt}`);
      await page.screenshot({ path: path.join(SHOTS, "composer-pulseend-karli-optimum-dark-1440.png") });
    }

    // ---------------------------------------------------------------- shared by the drives with their own cycle: tiles, RUN, drive swap
    const FIVE = "g2_0,hom_I,n_ph,B_first_lens,rate_detected_Hz", SIX = "g2_0,hom_I,B_first_lens,rate_detected_Hz,F_P_eff,tau_ps";
    const tiles = () => page.$$eval(".ws-compose .readout", (els) => els.map((e) => ({ k: e.dataset.readout, state: e.dataset.state, tag: !!e.querySelector(".tag"), value: e.querySelector(".ro-value")?.textContent || "" })));
    const keys = async () => (await tiles()).map((t) => t.k).join(",");
    const runNow = async () => {
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.ok === "true" && !document.querySelector(".ws-compose .run-key").disabled, null, { timeout: 90000 });
      const respP = page.waitForResponse((r) => r.url().endsWith("/api/compose/run") && r.request().method() === "POST", { timeout: 120000 });
      await page.click(".ws-compose .run-key");
      const body = await (await respP).json();
      const state = await waitRun(page, 600000);
      const result = body.result || (await (await fetch(`${BASE}/api/jobs/${body.job_id}`)).json()).result;
      await settle(page);
      return { state, result };
    };
    const swapDrive = async (kind) => {
      await page.click('.ws-compose .kind-chip[data-axis="drive"]');
      await page.waitForSelector(".cp-entry", { timeout: 15000 });
      await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
      await page.click(`.cp-entry[data-kind="${kind}"]`);
      await page.waitForFunction((k) => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === k, kind, { timeout: 10000 });
    };

    // ---------------------------------------------------------------- one-way source: its own tiles, no Purcell lifetime, the density box
    {
      const errStart = errors.length;
      const leaf = (value, unit) => ({ value, unit, tag: "A", source: "composer verifier" });
      const spec = {
        schema: "fsim-composed/1", solver: "auto", T_K: leaf(77, "K"),
        material: { kind: "ingaasp_inp", params: { diameter_nm: leaf(11, "nm"), height_nm: leaf(6, "nm") } },
        structure: { kind: "open_cavity", params: { g_ueV: leaf(289, "ueV"), kappa_ueV: leaf(84, "ueV") } },
        drive: { kind: "electrical_one_way", params: {} }, setup: { kind: "lens_fibre_det", params: {} },
      };
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`${BASE}/#/start`, { waitUntil: "load" });
      await page.evaluate((s) => sessionStorage.setItem("fsim-studio:compose-seed", JSON.stringify(s)), { design: { composed: spec }, label: "one-way" });
      await page.goto("about:blank");
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === "electrical_one_way", null, { timeout: 60000 });
      check("one-way: before any run the shelf has the usual six tiles", (await keys()) === SIX, await keys());
      const one = await runNow();
      const five = await tiles();
      check("one-way: RUN gives five tiles, in order", one.state === "done" && five.map((t) => t.k).join(",") === FIVE, `${one.state}: ${five.map((t) => t.k).join(",")}`);
      check("one-way: each of the five has a value and a provenance tag", five.every((t) => t.state === "value" && t.value && t.tag), JSON.stringify(five));
      const shownNph = await page.evaluate(async (v) => {
        const { fmt } = await import("/js/ui/format.js");
        return { got: document.querySelector('.ws-compose .readout[data-readout="n_ph"] .ro-value')?.textContent, want: fmt(v) };
      }, one.result?.scalars?.n_ph);
      const norm = (t) => String(t).replace(/\s+/g, "");
      check("one-way: n_ph on the page equals the n_ph of the API answer of that run", norm(shownNph.got) === norm(shownNph.want) && shownNph.want !== "n/a", JSON.stringify(shownNph));
      check("one-way: no F_P_eff tile and no tau_ps tile", !five.some((t) => t.k === "F_P_eff" || t.k === "tau_ps"));
      await page.click('.ws-compose .readout[data-readout="n_ph"] .ro-why');
      await page.waitForSelector(".why", { timeout: 5000 });
      const why = await page.$eval(".why", (e) => ({ katex: e.querySelectorAll(".katex").length, bad: e.querySelectorAll(".katex-error").length, text: e.textContent }));
      check("one-way: the why of n_ph is typeset and names the hole states", why.katex >= 2 && !why.bad && /averaged over all hole states/.test(why.text), JSON.stringify({ katex: why.katex, bad: why.bad }));
      await page.keyboard.press("Escape");
      await page.waitForFunction(() => /emitted [1-9]/.test(document.querySelector('.ws-compose .v3-emission[data-state="result"] .v3-em-count')?.textContent || ""), null, { timeout: 30000 }).catch(() => {});
      const em = await page.evaluate(() => { const e = document.querySelector(".ws-compose .v3-emission"); return e ? { state: e.dataset.state, count: e.querySelector(".v3-em-count").textContent, scale: e.querySelector(".v3-em-scale").textContent } : null; });
      check("one-way: the emission animation plays and shows no decay time", em?.state === "result" && /emitted [1-9]/.test(em.count) && !/decay|τ/.test(em.scale), JSON.stringify(em));
      check("one-way: with no decay time the plate still gives the scale of the pulse spacing", /pulses .* MHz: 1 ns = /.test(em?.scale || "") && !/same scale/.test(em?.scale || ""), em?.scale);
      await page.click('.ws-compose .mount-body[data-axis="drive"]');
      await page.waitForSelector(".ws-compose .sheet[data-axis=drive] .fr-num", { timeout: 15000 });
      await settle(page, 900);
      const cut = await page.$$eval(".ws-compose .sheet .fr-num", (els) => els.filter((e) => e.offsetParent && e.scrollWidth > e.clientWidth + 1).map((e) => e.value));
      check("one-way: no numeric field in the drive sheet clips its value", cut.length === 0, JSON.stringify(cut.slice(0, 4)));
      const checked = await page.evaluate(async (sp) => (await import("/js/api.js")).composeValidate(sp), spec);
      const [densPath, dens] = Object.entries(checked.resolved || {}).find(([k]) => k.endsWith("layer_density_cm2")) || [null, null];
      const box = await page.$eval('.ws-compose .sheet .field-row[data-path$="layer_density_cm2"] .fr-point .fr-num', (e) => e.value).catch(() => "");
      check("one-way: the density box holds the resolved value, in exponent form", !!densPath && box !== "" && Number(box) === dens.value && /^[0-9.]+e[0-9]+$/.test(box), `box ${box}, resolved ${dens?.value}`);
      await swapDrive("electrical_pulsed");
      check("one-way: after the drive swap the usual six tiles are back before RUN", (await keys()) === SIX, await keys());
      const two = await runNow();
      check("one-way: RUN with electrical_pulsed shows the usual six tiles", two.state === "done" && (await keys()) === SIX, `${two.state}: ${await keys()}`);
      await swapDrive("electrical_one_way");
      const three = await runNow();
      const back = await tiles();
      check("one-way: swapped back, RUN shows the five tiles with values again", three.state === "done" && back.map((t) => t.k).join(",") === FIVE && back.every((t) => t.state === "value"), `${three.state}: ${back.map((t) => `${t.k}:${t.state}`).join(" ")}`);
      check("one-way: no console errors", errors.length === errStart, errors.slice(errStart, errStart + 3).join(" | "));
    }

    // ---------------------------------------------------------------- one-hole source: opened from the Examples menu, its own tiles and texts
    {
      const errStart = errors.length;
      const openDrivePicker = async () => {
        await page.click('.ws-compose .kind-chip[data-axis="drive"]');
        await page.waitForSelector(".cp-entry", { timeout: 15000 });
        await page.waitForFunction(() => !/Checking/.test(document.querySelector(".cp-note")?.textContent || ""), null, { timeout: 120000 });
      };
      const whyOfNph = async () => {
        await page.click('.ws-compose .readout[data-readout="n_ph"] .ro-why');
        await page.waitForSelector(".why", { timeout: 5000 });
        const why = await page.$eval(".why", (e) => ({ katex: e.querySelectorAll(".katex").length, bad: e.querySelectorAll(".katex-error").length, text: e.textContent }));
        await page.keyboard.press("Escape");
        await page.waitForTimeout(300);
        return why;
      };
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.evaluate(() => localStorage.setItem("fsim-studio:prefs", JSON.stringify({ theme: "dark" })));
      await page.goto("about:blank");
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await pickExample(page, "example-pillar-resonant");
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      await openDrivePicker();
      const off = await page.$eval('.cp-entry[data-kind="electrical_one_hole"]', (e) => ({ incompat: e.dataset.incompatible, why: e.querySelector(".cp-why")?.textContent.trim() || "" }));
      check("one-hole: on the default InAs/GaAs dot the drive is greyed and says why in plain words", off.incompat === "true" && off.why.startsWith("one-hole source:"), JSON.stringify(off));
      await page.keyboard.press("Escape");
      await page.waitForTimeout(300);
      await pickExample(page, "example-electrical-inas");
      await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === "electrical_one_hole", null, { timeout: 60000 });
      check("one-hole: before any run the shelf has the usual six tiles", (await keys()) === SIX, await keys());
      const one = await runNow();
      const five = await tiles();
      check("one-hole: RUN gives five tiles, in order", one.state === "done" && five.map((t) => t.k).join(",") === FIVE, `${one.state}: ${five.map((t) => t.k).join(",")}`);
      check("one-hole: each of the five has a value and a provenance tag", five.every((t) => t.state === "value" && t.value && t.tag), JSON.stringify(five));
      const shownNph = await page.evaluate(async (v) => {
        const { fmt } = await import("/js/ui/format.js");
        return { got: document.querySelector('.ws-compose .readout[data-readout="n_ph"] .ro-value')?.textContent, want: fmt(v) };
      }, one.result?.scalars?.n_ph);
      const norm = (t) => String(t).replace(/\s+/g, "");
      check("one-hole: n_ph on the page equals the n_ph of the API answer of that run", norm(shownNph.got) === norm(shownNph.want) && shownNph.want !== "n/a", JSON.stringify(shownNph));
      const homSub = await page.$eval('.ws-compose [data-chart="hom"] .chart-sub', (e) => e.textContent);
      check("one-hole: the filled HOM plot carries its own caption, not the placeholder", /spectral diffusion/.test(homSub) && !/fill this plot/.test(homSub), homSub);
      check("one-hole: no F_P_eff tile and no tau_ps tile", !five.some((t) => t.k === "F_P_eff" || t.k === "tau_ps"));
      const why = await whyOfNph();
      check("one-hole: the why of n_ph is typeset and names the loading of the injector", why.katex >= 2 && !why.bad && /loaded correctly/.test(why.text) && !/hole states/.test(why.text), JSON.stringify({ katex: why.katex, bad: why.bad }));
      await page.waitForFunction(() => /emitted [1-9]/.test(document.querySelector('.ws-compose .v3-emission[data-state="result"] .v3-em-count')?.textContent || ""), null, { timeout: 30000 }).catch(() => {});
      const em = await page.evaluate(() => { const e = document.querySelector(".ws-compose .v3-emission"); return e ? { state: e.dataset.state, count: e.querySelector(".v3-em-count").textContent, scale: e.querySelector(".v3-em-scale").textContent } : null; });
      check("one-hole: the emission animation plays and shows no decay time", em?.state === "result" && /emitted [1-9]/.test(em.count) && !/decay|τ/.test(em.scale), JSON.stringify(em));
      await settle(page, 1200);
      await page.screenshot({ path: path.join(SHOTS, "composer-onehole-dark-1440.png") });
      await swapDrive("electrical_one_way");
      const two = await runNow();
      const other = await tiles();
      const whyOne = await whyOfNph();
      check("one-hole: swapped to electrical_one_way, RUN shows the five tiles and the first why of n_ph", two.state === "done" && other.map((t) => t.k).join(",") === FIVE && /averaged over all hole states/.test(whyOne.text) && !/loaded correctly/.test(whyOne.text), `${two.state}: ${other.map((t) => `${t.k}:${t.state}`).join(" ")}`);
      check("one-hole: no console errors", errors.length === errStart, errors.slice(errStart, errStart + 3).join(" | "));
    }

    // ---------------------------------------------------------------- boson sampler test: shown for a pulsed source, not for cw
    {
      const box = () => page.$eval(".ws-compose .sampler-box", (e) => ({ shown: !e.hidden && e.getClientRects().length > 0, goal: e.dataset.goal, rows: e.querySelectorAll("tbody tr").length, text: e.textContent }));
      await page.goto("about:blank");
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await pickExample(page, "example-electrical-q200k-inas");
      const good = await runNow();
      const b = await box();
      check("sampler test: shown for example-electrical-q200k-inas with the goal passed", good.state === "done" && b.shown && b.goal === "true" && b.rows === 4 && /Boson sampler test: good enough for 4 photons, and for 5 with detectors that give few false clicks/.test(b.text) && /pass/.test(b.text), `${good.state}: ${b.text.slice(0, 80)}`);
      check("sampler test: the InAs example says that a perfect gate is assumed", good.result?.sampler_check?.gate === "ideal" && /This result assumes a perfect gate/.test(b.text), `${good.result?.sampler_check?.gate}`);
      await page.$eval(".ws-compose .sampler-box", (e) => e.scrollIntoView({ block: "center" }));
      await settle(page);
      await page.screenshot({ path: path.join(SHOTS, "composer-sampler-dark-1440.png") });
      // the same source with a poorer output: 0.552 x 0.5 = 0.276 photons per cycle misses the 0.30 that 4 photons need
      const poorSpec = await page.evaluate(async () => (await (await fetch("/api/compose/examples")).json()).find((e) => e.name === "example-electrical-q200k-inas").design.composed);
      poorSpec.structure.params.eta_out.value = 0.5;
      await page.evaluate((s) => sessionStorage.setItem("fsim-studio:compose-seed", JSON.stringify(s)), { design: { composed: poorSpec }, label: "poor output" });
      await page.goto("about:blank");
      await page.goto(`${BASE}/#/compose`, { waitUntil: "load" });
      await page.waitForFunction(() => document.querySelector('.ws-compose .kind-chip[data-axis="drive"]')?.dataset.kind === "electrical_one_hole", null, { timeout: 60000 });
      const weak = await runNow();
      const w = await box();
      check("sampler test: a source that misses the goal says which number is short, and only that one", weak.state === "done" && w.shown && w.goal === "false" && /Boson sampler test: not yet, photons per cycle 0\.27\d*, needs 0\.3(?!.*;)/.test(w.text.split("Photons at once")[0]) && /fail/.test(w.text), `${weak.state}: ${w.text.slice(0, 110)}`);
      await page.$eval(".ws-compose .sampler-box", (e) => e.scrollIntoView({ block: "center" }));
      await settle(page);
      await page.screenshot({ path: path.join(SHOTS, "composer-sampler-short-dark-1440.png") });
      await pickExample(page, "example-electrical-q200k-ingaasp");
      const real = await runNow();
      const r = await box();
      check("sampler test: the InGaAsP example with the real gate misses the goal by its g2 only and does not mention a perfect gate", real.state === "done" && r.shown && r.goal === "false" && /Boson sampler test: not yet, g\(2\).*0\.02\d*, needs at most 0\.02/.test(r.text.split("Photons at once")[0]) && !/;/.test(r.text.split("Photons at once")[0]) && real.result?.sampler_check?.gate === "real" && !/perfect gate|false$|null$|undefined/.test(r.text.trim()), `${real.state}: ${real.result?.sampler_check?.gate} ${r.text.slice(0, 80)}`);
      await page.$eval(".ws-compose .sampler-box", (e) => e.scrollIntoView({ block: "center" }));
      await settle(page);
      await page.screenshot({ path: path.join(SHOTS, "composer-sampler-real-gate-dark-1440.png") });
      await pickExample(page, "example-pillar-resonant");
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 60000 });
      await swapDrive("cw_resonant");
      const cw = await runNow();
      const c = await box();
      check("sampler test: not shown for a cw design", cw.state === "done" && cw.result?.sampler_check === null && !c.shown, `${cw.state}: ${JSON.stringify(cw.result?.sampler_check)} ${c.shown}`);
    }

    // R2 audit 14: every screenshot THIS run wrote must be a real image (pixel variance, colour share), not just exist
    {
      const { assertPng } = require("./png_check.cjs");
      const t0 = Date.now() - process.uptime() * 1000;
      const badPng = [];
      let nPng = 0;
      for (const dir of [SHOTS]) {
        if (!fs.existsSync(dir)) continue;
        for (const f of fs.readdirSync(dir)) {
          if (!f.endsWith(".png") || f === "failure.png" || !/^(composer|finish-composer)-/.test(f)) continue;
          const full = path.join(dir, f);
          if (fs.statSync(full).mtimeMs < t0) continue;
          nPng++;
          const r = assertPng(full);
          if (!r.ok) badPng.push(`${f}: ${r.reason}`);
        }
      }
      check(`screenshots of this run are non-blank (${nPng} PNGs)`, nPng > 0 && badPng.length === 0, badPng.join(" | "));
    }
    check("no console errors", errors.length === 0, errors.slice(0, 3).join(" | ") + (notFound.length ? ` | 404s: ${notFound.slice(0, 5).join(", ")}` : ""));
  } catch (e) {
    check("verifier ran to the end", false, `${e.stack || e.message}${errors.length ? ` | page errors: ${errors.slice(0, 3).join(" | ")}` : ""}`);
  } finally {
    await browser.close();
    OWN?.stop();
  }
  const passed = results.filter((r) => r.ok).length;
  console.log(`${passed}/${results.length} composer checks passed`);
  process.exit(passed === results.length ? 0 : 1);
})();
