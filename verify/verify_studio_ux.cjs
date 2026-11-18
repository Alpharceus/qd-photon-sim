// FSIM Studio usability pass (spec wg-ui-1): Playwright checks at 1024x768 AND 1440x900.
//
//   node verify/verify_studio_ux.cjs http://127.0.0.1:8840      (run_all.py passes its server URL)
//   node verify/verify_studio_ux.cjs                            (starts its own private server on 8793)
//
// Per viewport: the empty hash opens #/start; the three start tiles navigate to the Composer, Papers and Explain; the rail
// labels are visible without hover (9 labels, 3 group captions); RUN is the top element at its centre on the Composer and
// the Designer (P0-1: nothing paints over it); the Composer shows the tag legend and its one-line "which builder" note;
// after a run no element text on the Composer or the Designer reads like an internal switch id (/\w+\.\w+=(true|false)/);
// after a Composer point run the 3D canvas changes between two captures 500 ms apart (emission animation running) and the
// HUD counter's beta and the beta readout tile equal the API's run.scalars.beta (re-posted spec) to the displayed precision. With prefers-reduced-motion emulated, two
// captures 500 ms apart are identical. Exits 0 iff every check passes; prints "N/N ux checks passed".
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
let chromium;
try {
  ({ chromium } = require(path.join(ROOT, ".workers", "studio", "node", "node_modules", "playwright")));
} catch {
  try { ({ chromium } = require(path.join(ROOT, ".workers", "studio", "node", "node_modules", "playwright-core"))); } catch { ({ chromium } = require("playwright")); }
}

const results = [];
function check(name, ok, detail = "") {
  results.push(!!ok);
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${!ok && detail ? ` -- ${String(detail).slice(0, 400)}` : ""}`);
}

const ID_RE = /\w+\.\w+=(true|false)/;
const DESIGN_CARD = "edge-inp-gainp-design";

async function waitState(page, scope, ms = 180000) {
  await page.waitForFunction((s) => {
    const st = document.querySelector(`${s} .status-word`)?.dataset.state;
    return st === "done" || st === "error" || st === "saved";
  }, scope, { timeout: ms }).catch(() => {});
  return page.evaluate((s) => document.querySelector(`${s} .status-word`)?.dataset.state, scope);
}

/** RUN is the element at its own centre once it has been scrolled into view (P0-1). */
async function runOnTop(page) {
  const key = page.locator(".run-key").first();
  await key.scrollIntoViewIfNeeded().catch(() => {});
  await page.waitForTimeout(250);
  return page.evaluate(() => {
    const b = document.querySelector(".run-key");
    if (!b) return { ok: false, why: "no RUN key" };
    const r = b.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const hit = document.elementFromPoint(x, y);
    const inView = y >= 0 && y <= window.innerHeight && x >= 0 && x <= window.innerWidth;
    return { ok: inView && !!hit && (hit === b || b.contains(hit)), hit: hit ? `${hit.tagName}.${String(hit.className).slice(0, 60)}` : null, x: Math.round(x), y: Math.round(y) };
  });
}

async function idText(page, scope) {
  return page.evaluate(([s, src]) => {
    const re = new RegExp(src);
    const bad = [];
    const walk = document.createTreeWalker(document.querySelector(s) || document.body, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walk.nextNode())) if (re.test(n.textContent)) bad.push(n.textContent.trim().slice(0, 120));
    // option labels and the context bar labels count too
    for (const e of document.querySelectorAll(".ctxbar *")) if (e.children.length === 0 && re.test(e.textContent)) bad.push(e.textContent.trim().slice(0, 120));
    return bad;
  }, [scope, ID_RE.source]);
}

const canvasShot = (page) => page.locator(".ws-compose .viewport-slot canvas.v3-canvas").first().screenshot({ animations: "allow" });
const num = (t) => { const m = String(t || "").replace(/−/g, "-").match(/-?\d+(?:\.\d+)?(?:e-?\d+)?/i); return m ? Number(m[0]) : NaN; };

async function composerRun(page) {
  await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 }).catch(() => {});
  await page.waitForFunction(() => document.querySelector(".ws-compose .viewport-slot")?.dataset.ready === "1", null, { timeout: 60000 }).catch(() => {});
  await page.click('.ws-compose .seg[data-value="point"]').catch(() => {});
  await page.click(".ws-compose .run-key");
  const st = await waitState(page, ".ws-compose");
  await page.waitForTimeout(600);
  return st;
}

async function main() {
  let base = process.argv[2] ? process.argv[2].replace(/\/$/, "") : null;
  let srv = null;
  if (!base) {
    const { startStudioServer } = require("./studio_server.cjs");
    srv = await startStudioServer(ROOT, 8793);
    base = srv.base;
  }
  const browser = await chromium.launch({ args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const errors = [];
  try {
    for (const [w, hh] of [[1024, 768], [1440, 900]]) {
      const tag = `${w}x${hh}`;
      const ctx = await browser.newContext({ viewport: { width: w, height: hh } });
      const page = await ctx.newPage();
      page.on("pageerror", (e) => errors.push(`${tag} pageerror: ${e.message}`));
      let lastRunBody = null;      // the Composer's own POST /api/compose/run body (the HUD check re-posts it)
      page.on("request", (r) => { if (r.method() === "POST" && r.url().endsWith("/api/compose/run")) lastRunBody = r.postData(); });

      // ---- start page (P1-1)
      await page.goto(`${base}/`, { waitUntil: "load" });
      await page.waitForSelector(".start-tile", { timeout: 30000 }).catch(() => {});
      check(`${tag} an empty hash opens #/start`, (await page.evaluate(() => location.hash)) === "#/start");
      const tiles = await page.$$eval(".start-tile", (els) => els.map((e) => e.getAttribute("href")));
      check(`${tag} three start tiles: Build, Reproduce, Learn`, tiles.length === 3, JSON.stringify(tiles));
      const which = await page.$$eval(".start-which .sw-line", (els) => els.map((e) => e.dataset.which));
      check(`${tag} the start page explains Composer vs Designer in one line each`, which.includes("composer") && which.includes("designer"), which.join(","));
      for (const [tile, want, sel] of [["build", "#/compose", ".ws-compose"], ["reproduce", "#/papers", "#workspace[data-ws='papers']"], ["learn", "#/explain", "#workspace[data-ws='explain']"]]) {
        await page.goto(`${base}/#/start`, { waitUntil: "load" });
        await page.waitForSelector(`.start-tile[data-tile="${tile}"]`, { timeout: 20000 });
        await page.click(`.start-tile[data-tile="${tile}"]`);
        await page.waitForSelector(sel, { timeout: 30000 }).catch(() => {});
        const hsh = await page.evaluate(() => location.hash);
        check(`${tag} start tile "${tile}" navigates to ${want}`, hsh.startsWith(want), hsh);
      }

      // ---- rail labels (P1-3)
      const rail = await page.evaluate(() => ({
        labels: [...document.querySelectorAll(".rail-label")].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && getComputedStyle(e).opacity !== "0" && getComputedStyle(e).visibility !== "hidden" && r.right <= document.querySelector(".rail").getBoundingClientRect().right + 1; }).map((e) => e.textContent),
        groups: [...document.querySelectorAll(".rail-group-cap")].filter((e) => e.getBoundingClientRect().width > 0).map((e) => e.textContent),
      }));
      check(`${tag} rail labels are visible without hover (9) and grouped Build / Validate / Learn`, rail.labels.length === 9 && rail.groups.join(",") === "Build,Validate,Learn", JSON.stringify(rail));

      // ---- Composer (fresh browser context: first visit)
      await page.goto(`${base}/#/compose`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      await page.waitForFunction(() => document.querySelector(".ws-compose .plaque")?.dataset.status === "pass", null, { timeout: 90000 }).catch(() => {});
      const legend = await page.evaluate(() => { const l = document.querySelector(".ws-compose .tag-legend"); return l ? { vis: l.getBoundingClientRect().height > 0, t: l.textContent } : null; });
      check(`${tag} Composer: tag legend at the point of use`, !!legend && legend.vis && /verified/.test(legend.t) && /assumption/.test(legend.t) && /widest/.test(legend.t), JSON.stringify(legend));
      const chipsTitled = await page.$$eval(".ws-compose .tag", (els) => els.length > 0 && els.every((e) => (e.getAttribute("title") || "").length > 8));
      check(`${tag} Composer: every tag chip has a tooltip`, chipsTitled);
      check(`${tag} Composer: the header says which builder to use`, await page.$eval(".ws-compose .ws-which", (e) => /Designer/.test(e.textContent) && e.getBoundingClientRect().height > 0).catch(() => false));
      if (w === 1440) {
        const steps = await page.$eval(".ws-compose .board-steps", (e) => !e.hidden && e.getBoundingClientRect().height > 0).catch(() => false);
        check(`${tag} Composer: the three-step guide is visible before the first run`, steps);
      }
      const rc = await runOnTop(page);
      check(`${tag} Composer: RUN is the top element at its centre`, rc.ok, JSON.stringify(rc));

      const st = await composerRun(page);
      check(`${tag} Composer: a point run completes`, st === "done", st);
      const badC = await idText(page, "#workspace");
      check(`${tag} Composer: no internal switch ids in the UI text after a run`, badC.length === 0, badC.join(" | "));
      await page.waitForFunction(() => document.querySelector(".ws-compose .v3-emission")?.dataset.state === "result", null, { timeout: 15000 }).catch(() => {});
      const a = await canvasShot(page);
      await page.waitForTimeout(500);
      const b = await canvasShot(page);
      check(`${tag} Composer: the 3D canvas changes between two captures 500 ms apart (emission animation)`, !a.equals(b));
      const hud = await page.evaluate(() => ({
        head: document.querySelector(".ws-compose .v3-emission .v3-em-head")?.textContent || "",
        running: document.querySelector(".ws-compose .v3-emission")?.dataset.running,
        tile: document.querySelector(".ws-compose .beta-line .bl-v")?.textContent || "",
        scale: document.querySelector(".ws-compose .v3-emission .v3-em-scale")?.textContent || "",
      }));
      const hv = num(hud.head.split("=")[1]), tv = num(hud.tile);
      // the number the HUD should state, straight from the API: the same spec re-posted (a cache hit), beta else B_first_lens
      const apiV = lastRunBody ? await page.evaluate(async (body) => {
        const res = await fetch("/api/compose/run", { method: "POST", headers: { "Content-Type": "application/json", "X-FSIM-Studio": "1" }, body });
        const j = await res.json();
        let r = j.result;
        for (let i = 0; !r && j.job_id && i < 600; i++) {
          const jj = await (await fetch(`/api/jobs/${j.job_id}`)).json();
          if (jj.state === "done") r = jj.result;
          else if (jj.state === "error" || jj.state === "failed") break;
          else await new Promise((r2) => setTimeout(r2, 500));
        }
        const s = r?.scalars || {};
        return Number.isFinite(s.beta) ? s.beta : Number.isFinite(s.B_first_lens) ? s.B_first_lens : null;
      }, lastRunBody).catch(() => null) : null;
      const dp = (t) => (String(t).match(/\.(\d+)/)?.[1]?.length) ?? 0;
      const hd = dp(hud.head.split("=")[1]?.split(":")[0]), td = dp(hud.tile);
      const within = (shown, d) => Number.isFinite(shown) && Number.isFinite(apiV) && Math.abs(shown - apiV) <= 0.5 * Math.pow(10, -d) + 1e-12;
      check(`${tag} Composer: HUD counter beta and the beta readout equal the API's run.scalars.beta (to displayed precision)`, within(hv, hd) && within(tv, td) && /of 100 photons/.test(hud.head), JSON.stringify({ ...hud, api: apiV }));
      check(`${tag} Composer: the HUD states the time scale ("1 ns = ...")`, /1 ns = /.test(hud.scale), hud.scale);
      const stale = await page.$eval(".ws-compose .readouts", (e) => e.classList.contains("is-stale"));
      check(`${tag} Composer: readouts are not dimmed once the run is done`, !stale);

      // ---- Designer
      await page.goto(`${base}/#/design/${DESIGN_CARD}`, { waitUntil: "load" });
      await page.waitForSelector(".ws-designer .run-key", { timeout: 60000 });
      await page.waitForTimeout(1500);
      const rd = await runOnTop(page);
      check(`${tag} Designer: RUN is the top element at its centre`, rd.ok, JSON.stringify(rd));
      check(`${tag} Designer: the header says which builder to use`, await page.$eval(".ws-designer .ws-which", (e) => /Composer/.test(e.textContent)).catch(() => false));
      await page.click(".ws-designer .run-key");
      const sd = await waitState(page, ".ws-designer", 300000);
      check(`${tag} Designer: a run completes`, sd === "done", sd);
      await page.waitForTimeout(800);
      const badD = await idText(page, "#workspace");
      check(`${tag} Designer: no internal switch ids in the UI text after a run`, badD.length === 0, badD.join(" | "));
      await ctx.close();
    }

    // ---- prefers-reduced-motion: a static frame and the counter
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
      const page = await ctx.newPage();
      page.on("pageerror", (e) => errors.push(`reduced pageerror: ${e.message}`));
      await page.goto(`${base}/#/compose`, { waitUntil: "load" });
      await page.waitForSelector(".ws-compose .mount .kind-chip", { timeout: 60000 });
      const st = await composerRun(page);
      check("reduced motion: a Composer point run completes", st === "done", st);
      await page.waitForFunction(() => document.querySelector(".ws-compose .v3-emission")?.dataset.state === "result", null, { timeout: 15000 }).catch(() => {});
      await page.waitForTimeout(800);
      const a = await canvasShot(page);
      await page.waitForTimeout(500);
      const b = await canvasShot(page);
      check("reduced motion: two captures 500 ms apart are identical", a.equals(b));
      const hud = await page.evaluate(() => ({ head: document.querySelector(".ws-compose .v3-emission .v3-em-head")?.textContent || "", running: document.querySelector(".ws-compose .v3-emission")?.dataset.running }));
      check("reduced motion: the counter still states the split and no loop runs", /of 100 photons/.test(hud.head) && hud.running === "0", JSON.stringify(hud));
      await ctx.close();
    }
    check("no page errors", errors.length === 0, errors.slice(0, 5).join(" | "));
  } finally {
    await browser.close();
    srv?.stop();
  }
  const n = results.filter(Boolean).length;
  console.log(`${n}/${results.length} ux checks passed`);
  process.exit(n === results.length ? 0 : 1);
}

main().catch((e) => { console.error(e); console.log(`${results.filter(Boolean).length}/${results.length + 1} ux checks passed`); process.exit(1); });
