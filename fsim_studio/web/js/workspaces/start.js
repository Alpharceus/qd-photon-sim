// Start workspace (wg-ui-1, P1-1): the default route. Three task tiles (Build / Reproduce / Learn), one line each on
// which device builder to use, and the runs made in this browser. The verdict board moved to "Status" (#/overview);
// nothing here computes or summarises a verdict.
import { h, clear } from "../ui/dom.js";
import { icon } from "../ui/icons.js";

const TILES = [
  { id: "build", href: "#/compose", iconName: "compose", title: "Build a device", verb: "Open the Composer",
    body: "Pick any dot, structure, drive and setup, run it, and read g²(0), indistinguishability and brightness with provenance on every number." },
  { id: "reproduce", href: "#/papers", iconName: "papers", title: "Reproduce a paper", verb: "Open Papers",
    body: "Choose a published device, run the model at its stated conditions and see model against paper, item by item." },
  { id: "learn", href: "#/explain", iconName: "explain", title: "Learn the physics", verb: "Open Explain",
    body: "Interactive explainers: the photon cascade, the spectral window, phonons, pulsed and cw g²(0)." },
];

// "Build a device" quick starts (wg-ui-2): class examples from cards/composed, opened in the Composer by name.
const QUICK = [
  { name: "example-electrical-ingaasp", title: "Electrical source, InGaAsP dot", sub: "one electron per clock cycle at 77 K, no laser" },
  { name: "example-electrical-inas", title: "Electrical source, InAs dot", sub: "one hole per clock cycle at 77 K, no laser" },
  { name: "example-gaas-on-sin", title: "QD on a SiN chip", sub: "GaAs nanobeam on a Si₃N₄ strip, computed taper" },
  { name: "example-gaas-on-lnsin", title: "QD on LN-on-SiN", sub: "GaAs nanobeam on LiNbO₃ bonded over Si₃N₄" },
  { name: "example-inp-on-tfln", title: "Telecom QD on thin-film LN", sub: "InP nanobeam on an x-cut LiNbO₃ ridge" },
];

let M = null;

export function mount(el, ctx) {
  M = { el, ctx };
  el.classList.add("ws-start");
  render();
}

export function unmount() {
  if (!M) return;
  M.el.classList.remove("ws-start");
  M = null;
}

function when(t) {
  const d = new Date(t);
  if (Number.isNaN(d.getTime())) return "";
  const s = (Date.now() - d.getTime()) / 1000;
  if (s < 90) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

function render() {
  const recent = M.ctx.recentRuns?.() || [];
  clear(M.el).append(h("div.start",
    h("header.ws-head.start-head",
      h("div", h("h1.ws-title", "FSIM Studio"),
        h("p.ws-sub", "Design, run and compare quantum-dot single-photon sources. Every number carries a provenance tag."))),
    h("nav.start-tiles", { "aria-label": "Start a task" },
      TILES.map((t) => h("a.start-tile", { href: t.href, dataset: { tile: t.id } },
        h("span.st-ico", icon(t.iconName, { size: 28 })),
        h("span.st-title", t.title),
        h("span.st-body", t.body),
        h("span.st-go", t.verb, icon("chevronRight", { size: 16 }))))),
    h("section.start-quick", { "aria-label": "Quick starts: build a device" },
      h("h2.engrave", "Build a device: quick starts"),
      h("ul.sq-list", QUICK.map((q) => h("li", h("a.sq-item", { href: `#/compose/${q.name}`, dataset: { quick: q.name } },
        h("span.sq-name", q.title), h("span.sq-sub", q.sub)))))),
    h("section.start-which", { "aria-label": "Which device builder" },
      h("h2.engrave", "Two device builders"),
      h("p.sw-line", { dataset: { which: "composer" } }, h("a", { href: "#/compose" }, "Composer"), ": any dot × structure × drive from the registry. Start here for a new device."),
      h("p.sw-line", { dataset: { which: "designer" } }, h("a", { href: "#/design" }, "Designer"), ": the fixed, validated platform cards (InP edge, planar nitride, nanowires) with their campaign verdicts."),
      h("p.sw-line.sw-status", { dataset: { which: "status" } }, h("a", { href: "#/overview" }, "Status"), ": the research verdict board, one plaque per campaign.")),
    h("section.start-recent", { "aria-label": "Recent runs" },
      h("h2.engrave", "Recent runs"),
      recent.length
        ? h("ul.sr-list", recent.map((r) => h("li", h("a.sr-item", { href: r.hash, title: r.run_id },
          h("span.sr-where", r.where), h("span.sr-name", r.label || r.run_id), h("span.sr-id", r.run_id), h("span.sr-when", when(r.at))))))
        : h("p.sr-none", "No runs in this browser yet. Press RUN in the Composer or the Designer and the run is listed here."))));
}
