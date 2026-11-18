// Hybrid waveguide in the Studio (spec wg-ui-2): Playwright checks at 1440x900 AND 1024x768.
//
//   node verify/verify_hybrid_ui.cjs http://127.0.0.1:8840      (run_all.py passes its server URL)
//   node verify/verify_hybrid_ui.cjs                            (starts its own private server on 8796)
//
// For each of the three hybrid class examples (cards/composed/example-gaas-on-sin, -gaas-on-lnsin, -inp-on-tfln), opened in
// the Composer by name (#/compose/<example>):
//   - the 3D viewport draws the hybrid builder (webgl mode, builder hybrid_waveguide; not the fallback plate);
//   - RUN finishes; the coupling ON / OFF pair fills both columns; switching the coupling OFF (mount switch) flips the
//     active column, and the OFF column reads beta 0, B on chip 0 and a longer lifetime than ON; the 3D chip chain fades
//     (built.patch, no rebuild) and switching back ON restores it;
//   - the mode-profile panel shows two heatmaps whose n_eff equals POST /api/compose/mode_profile to the shown precision,
//     and the maps' n_eff equals the chain's (POST /api/compose/hybrid on.n_eff / on.n_eff_iiiv: the same window);
//   - the numbers panel lists beta with an interval [lo, hi] from the F_bg class range;
//   - the 3D canvas changes between two captures 500 ms apart (emission animation) and the HUD shows the chain stages.
// Then, with prefers-reduced-motion emulated, two captures 500 ms apart are identical. The Start page lists the three
// quick starts and the Explain tab "Dot-waveguide coupling" typesets its derivation. Exits 0 iff every check passes;
// prints "N/N hybrid ui checks passed".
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

const EXAMPLES = ["example-gaas-on-sin", "example-gaas-on-lnsin", "example-inp-on-tfln"];
const VIEWPORTS = [[1440, 900], [1024, 768]];
const SCOPE = ".ws-compose";

async function waitDone(page, ms = 300000) {
  await page.waitForFunction((s) => {
    const st = document.querySelector(`${s} .status-word`)?.dataset.state;
    return st === "done" || st === "error";
  }, SCOPE, { timeout: ms }).catch(() => {});
  return page.evaluate((s) => document.querySelector(`${s} .status-word`)?.dataset.state, SCOPE);
}

const canvasShot = (page) => page.locator(`${SCOPE} .viewport-slot canvas.v3-canvas`).first().screenshot({ animations: "allow" });

async function openExample(page, base, name) {
  await page.goto(`${base}/#/compose/${name}`, { waitUntil: "load" });
  await page.waitForFunction((s) => document.querySelector(`${s} .plaque`)?.dataset.status === "pass", SCOPE, { timeout: 120000 }).catch(() => {});
  await page.waitForFunction((s) => document.querySelector(`${s} .viewport-slot`)?.dataset.ready === "1", SCOPE, { timeout: 90000 }).catch(() => {});
  await page.waitForTimeout(400);
}

async function pairState(page) {
  return page.evaluate(() => {
    const t = document.querySelector(".hy-pair");
    if (!t) return null;
    const cell = (row, st) => {
      const td = t.querySelector(`tr[data-row="${row}"] td[data-state="${st}"] .hy-v`);
      return td ? Number(td.dataset.value) : null;
    };
    const rows = ["tau", "beta", "B_chip", "g2", "hom_I", "hom_V_raw"];
    const out = { active: t.dataset.active };
    for (const st of ["on", "off"]) out[st] = Object.fromEntries(rows.map((r) => [r, cell(r, st)]));
    return out;
  });
}

async function main() {
  let base = process.argv[2] ? process.argv[2].replace(/\/$/, "") : null;
  let srv = null;
  if (!base) {
    const { startStudioServer } = require("./studio_server.cjs");
    srv = await startStudioServer(ROOT, 8796);
    base = srv.base;
  }
  const browser = await chromium.launch({ args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const errors = [];
  try {
    // ---- Start page quick starts and the Explain entry (once)
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      const page = await ctx.newPage();
      page.on("pageerror", (e) => errors.push(`start pageerror: ${e.message}`));
      await page.goto(`${base}/#/start`, { waitUntil: "load" });
      await page.waitForSelector(".sq-item", { timeout: 30000 }).catch(() => {});
      const quick = await page.$$eval(".sq-item", (els) => els.map((e) => e.dataset.quick));
      check("Start page lists the three hybrid quick starts", EXAMPLES.every((x) => quick.includes(x)), quick.join(","));
      await page.goto(`${base}/#/explain/wg-coupling`, { waitUntil: "load" });
      await page.waitForSelector(".xp-step", { timeout: 30000 }).catch(() => {});
      const xp = await page.evaluate(() => ({ steps: document.querySelectorAll(".xp-step").length, katex: document.querySelectorAll(".xp-step .katex-display").length, src: document.querySelectorAll(".xp-sources li").length }));
      check("Explain 'Dot-waveguide coupling': 8 steps, each with a KaTeX equation, and a source list", xp.steps === 8 && xp.katex >= 8 && xp.src >= 5, JSON.stringify(xp));
      await ctx.close();
    }

    for (const [w, hh] of VIEWPORTS) {
      for (const name of EXAMPLES) {
        const tag = `${w}x${hh} ${name}`;
        const ctx = await browser.newContext({ viewport: { width: w, height: hh } });
        const page = await ctx.newPage();
        page.on("pageerror", (e) => errors.push(`${tag} pageerror: ${e.message}`));
        await openExample(page, base, name);
        const vp = await page.evaluate((s) => {
          const slot = document.querySelector(`${s} .viewport-slot`);
          return { mode: slot?.dataset.mode, info: slot?.__viz3d?._info?.() || null };
        }, SCOPE);
        check(`${tag} the 3D canvas draws the hybrid builder (webgl, not the fallback)`, vp.mode === "webgl" && vp.info?.builder === "hybrid_waveguide", JSON.stringify(vp));
        check(`${tag} the Structure mount carries the coupling switch`, await page.locator(`${SCOPE} .coupling-switch .cs-btn`).count() === 2);

        // RUN (point)
        await page.click(`${SCOPE} .seg[data-value="point"]`).catch(() => {});
        await page.locator(`${SCOPE} .run-key`).scrollIntoViewIfNeeded().catch(() => {});
        await page.click(`${SCOPE} .run-key`);
        const st = await waitDone(page);
        check(`${tag} RUN finishes`, st === "done", st);
        // the counterpart state and the chain fill in the background
        await page.waitForFunction(() => {
          const t = document.querySelector(".hy-pair");
          return t && !t.querySelector(".hy-pending") && document.querySelector('.hy-rank[data-id="beta"] .hy-int');
        }, null, { timeout: 300000 }).catch(() => {});
        let ps = await pairState(page);
        check(`${tag} ON/OFF pair: both columns filled, ON active`, ps && ps.active === "on" && Number.isFinite(ps.on.beta) && Number.isFinite(ps.off.beta), JSON.stringify(ps));

        // emission animation: two captures 500 ms apart differ; the HUD shows the chain stages
        await page.waitForFunction((s) => document.querySelector(`${s} .v3-emission`)?.dataset.chain === "1", SCOPE, { timeout: 30000 }).catch(() => {});
        await page.locator(`${SCOPE} .viewport-slot`).scrollIntoViewIfNeeded().catch(() => {});
        const a = await canvasShot(page);
        await page.waitForTimeout(500);
        const b = await canvasShot(page);
        check(`${tag} the 3D canvas changes between two captures 500 ms apart (emission animation)`, !a.equals(b));
        const hud = await page.evaluate((s) => ({ head: document.querySelector(`${s} .v3-em-head`)?.textContent || "", stages: document.querySelectorAll(`${s} .v3-em-stage`).length, beta: document.querySelector(`${s} .v3-emission`)?.dataset.beta }), SCOPE);
        check(`${tag} HUD counter: "β = x: n of 100 into the beam mode" and four chain stage lines`, /β = .*of 100 photons into the beam mode/.test(hud.head) && hud.stages === 4, JSON.stringify(hud));

        // numbers panel: beta with its interval
        const nb = await page.evaluate(() => {
          const r = document.querySelector('.hy-rank[data-id="beta"]');
          const b = r?.querySelector(".hy-beta");
          return { n: document.querySelectorAll(".hy-rank").length, int: r?.querySelector(".hy-int")?.textContent || "", lo: Number(b?.dataset.lo), hi: Number(b?.dataset.hi), v: Number(r?.querySelector(".hy-v")?.dataset.value), cj: document.querySelectorAll(".hy-cj").length };
        });
        check(`${tag} numbers panel: 10 ranked rows, beta with an interval [lo, hi] around it, ranges labelled class judgement`, nb.n === 10 && /\[.+,.+\]/.test(nb.int) && nb.lo <= nb.v && nb.v <= nb.hi && nb.cj >= 5, JSON.stringify(nb));

        // mode profiles: two heatmaps, n_eff equal to the API's to the shown precision
        await page.waitForFunction(() => document.querySelectorAll(".mp-cell .js-plotly-plot .heatmaplayer, .mp-cell .js-plotly-plot .hm").length >= 2
          || document.querySelectorAll(".mp-cell .js-plotly-plot").length >= 2, null, { timeout: 180000 }).catch(() => {});
        await page.waitForTimeout(600);
        const mp = await page.evaluate(async () => {
          const shown = Object.fromEntries([...document.querySelectorAll(".mp-ann")].map((e) => [e.dataset.section, e.querySelector(".mp-neff")?.textContent]));
          const heat = [...document.querySelectorAll(".mp-cell .js-plotly-plot")].filter((p) => (p.data || []).some((t) => t.type === "heatmap")).length;
          return { shown, heat };
        });
        // the API's own numbers, followed through the job when not cached: the maps and the chain must agree with each other
        const apiJob = (url, nm) => page.evaluate(async ([u, n]) => {
          const ex = (await (await fetch("/api/compose/examples")).json()).find((e) => e.name === n);
          const res = await fetch(u, { method: "POST", headers: { "Content-Type": "application/json", "X-FSIM-Studio": "1" }, body: JSON.stringify({ spec: ex.design.composed }) });
          const j = await res.json();
          if (j.result) return j.result;
          for (let i = 0; i < 600; i++) {
            const jj = await (await fetch(`/api/jobs/${j.job_id}`)).json();
            if (jj.state === "done") return jj.result;
            if (jj.state === "error" || jj.state === "failed") return null;
            await new Promise((r2) => setTimeout(r2, 500));
          }
          return null;
        }, [url, nm]).catch(() => null);
        const api = await apiJob("/api/compose/mode_profile", name);
        const chain = await apiJob("/api/compose/hybrid", name);
        const shownOk = api && ["beam", "chip"].every((s) => mp.shown[s] === api.sections[s].n_eff.toFixed(4));
        // the mode maps are solved on the chain's window (fit_margins): their n_eff IS the chain's (chip section: on.n_eff;
        // III-V section: on.n_eff_iiiv), not a second solve on another window
        const near = (x, y) => Number.isFinite(x) && Number.isFinite(y) && Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(y));
        const chainOk = api && chain?.on && near(api.sections.chip.n_eff, chain.on.n_eff) && near(api.sections.beam.n_eff, chain.on.n_eff_iiiv);
        check(`${tag} mode-profile panel: two heatmaps, shown n_eff = the API's (4 decimals), and the maps' n_eff = the chain's (chip: on.n_eff, III-V: on.n_eff_iiiv)`, mp.heat === 2 && shownOk && chainOk,
          JSON.stringify({ heat: mp.heat, shown: mp.shown, api: api && { beam: api.sections.beam.n_eff, chip: api.sections.chip.n_eff }, chain: chain?.on && { n_eff: chain.on.n_eff, n_eff_iiiv: chain.on.n_eff_iiiv } }));

        // coupling OFF: the pair flips, OFF reads beta 0, B on chip 0, longer tau; the 3D chain fades without a rebuild
        const patched0 = await page.evaluate((s) => Number(document.querySelector(`${s} .viewport-slot`)?.dataset.patched || 0), SCOPE);
        await page.click(`${SCOPE} .coupling-switch .cs-btn[data-value="0"]`);
        await waitDone(page);
        await page.waitForTimeout(700);
        ps = await pairState(page);
        const offOk = ps && ps.active === "off" && ps.off.beta === 0 && ps.off.B_chip === 0 && ps.off.tau > ps.on.tau;
        check(`${tag} coupling OFF flips the pair: OFF beta 0, B on chip 0, tau longer than ON`, offOk, JSON.stringify(ps));
        const v3 = await page.evaluate((s) => { const sl = document.querySelector(`${s} .viewport-slot`); return { info: sl?.__viz3d?._info?.(), patched: Number(sl?.dataset.patched || 0), hud: sl?.querySelector(".v3-coupling")?.dataset.coupling }; }, SCOPE);
        check(`${tag} OFF greys the 3D chip chain in place (patched, no rebuild) and the HUD switch reads OFF`, v3.info?.coupled === false && v3.info?.fade === 0 && v3.patched > patched0 && v3.hud === "off", JSON.stringify(v3));
        const em = await page.evaluate((s) => document.querySelector(`${s} .viewport-slot`)?.__viz3d?._emission?.(), SCOPE);
        check(`${tag} OFF: every photon scatters (emission beta 0, no chain)`, em && Number(em.beta) === 0 && !em.chain, JSON.stringify(em && { beta: em.beta, chain: em.chain }));
        await page.click(`${SCOPE} .coupling-switch .cs-btn[data-value="1"]`);
        await waitDone(page);
        await page.waitForTimeout(700);
        ps = await pairState(page);
        const v4 = await page.evaluate((s) => document.querySelector(`${s} .viewport-slot`)?.__viz3d?._info?.(), SCOPE);
        check(`${tag} coupling back ON: pair active ON and the chain restored`, ps?.active === "on" && v4?.coupled === true && v4?.fade === 1, JSON.stringify({ a: ps?.active, v4 }));
        await ctx.close();
      }
    }

    // ---- reduced motion: static frame + counters
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
      const page = await ctx.newPage();
      page.on("pageerror", (e) => errors.push(`reduced pageerror: ${e.message}`));
      await openExample(page, base, EXAMPLES[0]);
      await page.click(`${SCOPE} .run-key`);
      await waitDone(page);
      await page.waitForFunction((s) => document.querySelector(`${s} .v3-emission`)?.dataset.chain === "1", SCOPE, { timeout: 300000 }).catch(() => {});
      await page.waitForTimeout(800);
      await page.locator(`${SCOPE} .viewport-slot`).scrollIntoViewIfNeeded().catch(() => {});
      const a = await canvasShot(page);
      await page.waitForTimeout(500);
      const b = await canvasShot(page);
      const txt = await page.evaluate((s) => document.querySelector(`${s} .v3-em-stages`)?.textContent || "", SCOPE);
      check("reduced motion: two captures 500 ms apart are identical", a.equals(b));
      check("reduced motion: the counters state the expected split per 100 (static frame)", /expected per 100/.test(txt), txt);
      await ctx.close();
    }
  } finally {
    await browser.close();
    if (srv) srv.stop();
  }
  check("no page errors", errors.length === 0, errors.slice(0, 3).join(" | "));
  const n = results.filter(Boolean).length;
  console.log(`${n}/${results.length} hybrid ui checks passed`);
  process.exit(n === results.length ? 0 : 1);
}

main().catch((e) => { console.error(e); process.exit(1); });
