// Emission animator (wg-ui-1, P1-9): pump pulses travel along the drive path, the dot glows and decays
// with the lifetime, and each emitted photon either leaves along the collection / guided mode (with
// probability beta, or a collection efficiency) or scatters into free space.  One animator serves every
// device builder through a generic hook:
//
//   built.emission = { dot: {pos: Vector3, r}, outputs: [{from: Vector3, dir: Vector3, len}], guided?: bool }
//
// A builder that sets nothing is covered by the defaults: the dot recorded by composeDot()
// (stage.dotAnchor), the output beams recorded by composeBeam() (stage.outputModes), else the centre of
// the device box with the mode leaving straight up through its top face.  A new structure builder
// (for example a hybrid waveguide with an on/off coupling switch) only has to call composeDot /
// composeBeam, or return built.emission with its guide's two ends as two outputs; setEmission({beta})
// then moves the split without a scene rebuild.
//
// Every number comes from the caller (the run's tau, f_rep, beta); nothing here computes physics.  Time
// is scaled for display and the HUD states the scale ("1 ns = 4.8 s").  When the pulse period and the
// lifetime cannot share one scale (tau << 1/f_rep, the usual case) the pulse train gets its own scale and
// the HUD names both.  Photons are counted by error diffusion, so after 100 photons exactly
// round(100 beta) went into the mode; the run then stops on a static frame (no idle render loop).
//
// prefers-reduced-motion: one static frame (a decaying glow and a fixed fan of photons in the stated
// split) plus the counter, and no animator.  A hidden tab pauses the loop; it resumes when visible.
import * as THREE from 'three';
import { fmt } from '../../ui/format.js';

const SRC_DIR = new THREE.Vector3(-0.84, 0.3, 0.46).normalize();     // drive.js: from the dot towards the laser head
const UP = new THREE.Vector3(0, 1, 0);
const N_RUN = 100;                                                   // photons in one result run
const POOL = 96;
const GENERIC = { tauD: 0.32, periodD: 0.85 };                      // RUN in progress: schematic pulses, not to scale
const DECAY_TARGET_S = 0.45;                                         // display decay time for the computed tau
const PERIOD_RANGE = [0.7, 1.6];                                     // display pulse period window (s)
const PHOTON_FLIGHT_S = 0.95;
const CHAIN_FLIGHT_S = 1.7;                                          // dot -> out-coupler along the drawn chain

function mulberry32(a) {
  return function rnd() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const fin = (v) => typeof v === 'number' && Number.isFinite(v);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/** "1 ns = 4.8 s" style: wall seconds per physical ns, two significant figures. */
function scaleText(sPerNs) {
  if (!fin(sPerNs) || sPerNs <= 0) return '';
  if (sPerNs >= 1) return `1 ns = ${Number(sPerNs.toPrecision(2))} s`;
  return `1 ns = ${Number((sPerNs * 1000).toPrecision(2))} ms`;
}

/** Resolve the generic hook (see the header) into world-space points. */
export function emissionGeometry(stage, built, devBox) {
  const box = devBox && !devBox.isEmpty() ? devBox : new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
  const size = box.getSize(new THREE.Vector3());
  const U = Math.max(size.y, 0.6 * Math.max(size.x, size.z), 1);
  const e = built?.emission || {};
  const anchor = e.dot || stage.dotAnchor || null;
  const dot = anchor?.pos ? anchor.pos.clone() : box.getCenter(new THREE.Vector3());
  const r = anchor?.r ?? Math.max(U * 0.01, 0.03);
  let outputs = (e.outputs || stage.outputModes || []).map((o) => ({
    from: o.from.clone(), dir: o.dir.clone().normalize(), len: o.len ?? Math.max(U * 0.8, 2),
  }));
  let byDefault = false;
  if (!outputs.length) {
    byDefault = true;
    outputs = [{ from: new THREE.Vector3(dot.x, box.max.y + 0.02, dot.z), dir: UP.clone(), len: Math.max(U * 0.8, 2) }];
  }
  return { dot, r, outputs, U, byDefault, guided: !!e.guided, chain: chainPaths(e.chain) };
}

// Multi-stage chain (wg-ui-2): {fwd: [Vector3...], bwd: [Vector3...], taper: {from, to}, chip: {from, to}, coupler: index,
// labels?}. Each path is a polyline with cumulative lengths; a loss "at" a segment range is a point inside it.
function polyline(pts) {
  const p = pts.map((v) => v.clone());
  const cum = [0];
  for (let i = 1; i < p.length; i++) cum.push(cum[i - 1] + p[i].distanceTo(p[i - 1]));
  return { pts: p, cum, total: cum[cum.length - 1] };
}
function chainPaths(c) {
  if (!c || !c.fwd?.length || !c.bwd?.length) return null;
  return { fwd: polyline(c.fwd), bwd: polyline(c.bwd), taper: c.taper, chip: c.chip, coupler: c.coupler, labels: c.labels || {} };
}
function pathPoint(pl, s) {
  const d = clamp(s, 0, 1) * pl.total;
  let i = 1;
  while (i < pl.cum.length - 1 && pl.cum[i] < d) i++;
  const a = pl.cum[i - 1], b = pl.cum[i];
  return pl.pts[i - 1].clone().lerp(pl.pts[i], b > a ? (d - a) / (b - a) : 0);
}
/** Fraction of the path length at position f (0..1) inside the segment range [from, to]. */
function rangeFrac(pl, from, to, f) {
  const a = pl.cum[from], b = pl.cum[to];
  return (a + (b - a) * f) / pl.total;
}

export class EmissionAnimator {
  /**
   * @param stage  core/stage.js Stage
   * @param hud    core/hud.js Hud (the counter plate is appended to hud.el)
   * @param geo    emissionGeometry() result
   * @param opts   {reducedMotion, pumpPaths: [{src: Vector3, end: Vector3, rgb}], rgb: [r,g,b] photon colour}
   */
  constructor(stage, hud, geo, { reducedMotion = false, pumpPaths = [], rgb = [1.0, 0.36, 0.3] } = {}) {
    this.stage = stage;
    this.geo = geo;
    this.reducedMotion = reducedMotion;
    this.state = 'idle';
    this.p = {};
    this.rnd = mulberry32(20261118);
    const U = geo.U;
    const pp = pumpPaths.length ? pumpPaths[0]
      : { src: geo.dot.clone().addScaledVector(SRC_DIR, clamp(U * 0.55, 1.6, 8)), end: geo.dot.clone().addScaledVector(SRC_DIR, Math.max(geo.r * 3.6, 0.14)), rgb: [1.0, 0.82, 0.42] };
    this.pump = pp;

    const g = new THREE.Group();
    g.name = 'emission';
    g.visible = false;
    stage.scene.add(g);
    this.group = g;
    // dot flash: an additive sphere over the built dot (the built dot itself is never touched, so the Designer playhead glow stays its own)
    const flashR = Math.max(geo.r * 4.2, U * 0.018, 0.06);
    this.flash = new THREE.Mesh(new THREE.SphereGeometry(flashR, 24, 16), new THREE.MeshBasicMaterial({
      color: new THREE.Color(...rgb), transparent: true, opacity: 0, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    this.flash.position.copy(geo.dot);
    this.flash.renderOrder = 7;
    this.flash.name = 'emission-flash';
    stage.markBloom(this.flash, 2.2);
    g.add(this.flash);
    // pump pulse: one travelling blob
    const pr = Math.max(U * 0.016, 0.05);
    this.pulse = new THREE.Mesh(new THREE.SphereGeometry(pr, 16, 10), new THREE.MeshBasicMaterial({
      color: new THREE.Color(...(pp.rgb || [1, 0.82, 0.42])), transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
    }));
    this.pulse.name = 'emission-pulse';
    this.pulse.visible = false;
    stage.markBloom(this.pulse, 2.0);
    g.add(this.pulse);
    // photons: one instanced pool
    const sr = Math.max(U * 0.011, 0.035);
    this.spr = new THREE.InstancedMesh(new THREE.SphereGeometry(sr, 10, 8), new THREE.MeshBasicMaterial({
      color: 0xffffff, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
    }), POOL);
    this.spr.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < POOL; i++) this.spr.setColorAt(i, new THREE.Color(1, 1, 1));
    this.spr.count = 0;
    this.spr.frustumCulled = false;
    this.spr.name = 'emission-photons';
    stage.markBloom(this.spr, 1.6);
    g.add(this.spr);
    this.rgbMode = rgb;
    this.rgbFree = rgb.map((v) => v * 0.45);
    this.parts = [];

    // HUD counter plate
    const plate = document.createElement('div');
    plate.className = 'v3-emission';
    plate.hidden = true;
    plate.innerHTML = '<div class="v3-em-head"></div><div class="v3-em-count"></div><div class="v3-em-stages" hidden></div><div class="v3-em-scale"></div><div class="v3-em-keys"></div>';
    this.el = plate;
    this.elHead = plate.querySelector('.v3-em-head');
    this.elCount = plate.querySelector('.v3-em-count');
    this.elScale = plate.querySelector('.v3-em-scale');
    this.elStages = plate.querySelector('.v3-em-stages');
    const keys = plate.querySelector('.v3-em-keys');
    this.btn = document.createElement('button');
    this.btn.type = 'button';
    this.btn.className = 'v3-btn v3-em-btn';
    this.btn.addEventListener('click', () => this.toggle());
    keys.appendChild(this.btn);
    hud.el.appendChild(plate);

    this._tick = (dt) => this._step(dt);
    this._ticking = false;
    this._paused = false;
    this._onVis = () => this._sync();
    document.addEventListener('visibilitychange', this._onVis);
  }

  /**
   * set({state: 'idle'|'running'|'result', beta, betaSym, betaWhat, tau_ps, f_rep_MHz})
   *   running: generic pulses as progress feedback (no numbers on the plate)
   *   result:  beta in [0, 1] (the split), tau_ps (glow decay), f_rep_MHz (pulse spacing; optional)
   */
  set(p = {}) {
    // a background result that changes nothing (same payload), or only adds the chain stages, must not restart the run
    if (this._sameRun(p)) return;
    const st = p.state || 'idle';
    this.p = { ...p };
    this.chainBase = { inMode: 0, emitted: 0 };
    this.state = st;
    this.parts.length = 0;
    this.spr.count = 0;
    this.t = 0;
    this.cycle = -1;
    this.acc = 0.5;              // error diffusion from one half: after n photons, round(n beta) went into the mode
    this.emitted = 0;
    this.inMode = 0;
    // chain mode (geo.chain + p.stages {f_dir, eta_t, eta_prop, eta_chip?}): per-stage error diffusion and counters
    const stg = p.stages;
    this.chainOn = st === 'result' && !!this.geo.chain && !!stg && [stg.f_dir, stg.eta_t, stg.eta_prop].every(fin);
    this.stg = this.chainOn ? { f_dir: clamp(stg.f_dir, 0, 1), eta_t: clamp(stg.eta_t, 0, 1), eta_prop: clamp(stg.eta_prop, 0, 1), eta_chip: fin(stg.eta_chip) ? stg.eta_chip : null } : null;
    this.accD = 0.5; this.accT = 0.5; this.accP = 0.5;
    this.nFwd = 0; this.nBwd = 0; this.nTaper = 0; this.nChip = 0;
    this.done = false;
    this.lastEmit = false;
    this.arrived = false;
    this.emitAt = null;
    this.tArr = null;
    this._paused = false;
    this.rnd = mulberry32(20261118);
    if (st === 'idle') {
      this.group.visible = false;
      this.el.hidden = true;
      this._sync();
      this.stage.requestRender();
      return;
    }
    // display time scales
    if (st === 'running') {
      this.tauD = GENERIC.tauD;
      this.periodD = GENERIC.periodD;
      this.beta = 0.5;
      this.scaleNote = 'computing: generic pulses, not to scale';
    } else {
      const tauNs = fin(p.tau_ps) && p.tau_ps > 0 ? p.tau_ps / 1000 : null;
      const perNs = fin(p.f_rep_MHz) && p.f_rep_MHz > 0 ? 1000 / p.f_rep_MHz : null;
      this.beta = clamp(fin(p.beta) ? p.beta : 0, 0, 1);
      const sDecay = tauNs ? DECAY_TARGET_S / tauNs : null;
      this.tauD = tauNs ? DECAY_TARGET_S : GENERIC.tauD;
      let sPulse = sDecay;
      if (perNs && sDecay) {
        const one = perNs * sDecay;
        if (one >= PERIOD_RANGE[0] && one <= PERIOD_RANGE[1]) this.periodD = one;
        else { this.periodD = clamp(one, PERIOD_RANGE[0], PERIOD_RANGE[1]); sPulse = this.periodD / perNs; }
      } else this.periodD = Math.max(GENERIC.periodD, this.tauD * 2.2);
      this.periodD = Math.max(this.periodD, this.tauD * 1.6);
      if (!sDecay && perNs) sPulse = this.periodD / perNs;                  // no decay time: only the pulse spacing has a scale
      const parts = [];
      if (sDecay) parts.push(`decay τ = ${fmt(p.tau_ps)} ps: ${scaleText(sDecay)}`);
      else parts.push('glow not to scale');
      if (perNs && sPulse && sPulse !== sDecay) parts.push(`pulses ${fmt(p.f_rep_MHz)} MHz: ${scaleText(sPulse)}`);
      else if (perNs) parts.push(`pulses ${fmt(p.f_rep_MHz)} MHz, same scale`);
      else parts.push('pulse spacing schematic (no repetition rate)');
      this.scaleNote = parts.join(' · ');
    }
    this.group.visible = true;
    this.el.hidden = false;
    this.el.dataset.state = st;
    if (st === 'result') {
      const sym = p.betaSym || 'β';
      const nIn = Math.round(this.beta * N_RUN);
      this.el.dataset.beta = String(p.beta);
      this.elHead.textContent = `${sym} = ${fmt(p.beta)}: ${nIn} of ${N_RUN} photons ${p.betaWhat || 'into the mode'}`;
    } else {
      delete this.el.dataset.beta;
      this.elHead.textContent = 'Running: pulses drive the dot while the model computes';
    }
    this.elScale.textContent = this.reducedMotion ? `${this.scaleNote} · animation off (reduced motion)` : this.scaleNote;
    this.btn.hidden = this.reducedMotion || st !== 'result';
    this.elStages.hidden = !this.chainOn;
    this.el.dataset.chain = this.chainOn ? '1' : '0';
    if (this.reducedMotion) this._staticFrame();
    this._counter();
    this._sync();
    this.stage.requestRender();
  }

  /** True when p is the playing result again (nothing to do) or the same result plus its chain stages (switched in place:
   *  the photons already emitted keep their paths; the stage counters start from here). */
  _sameRun(p) {
    if (this.state !== 'result' || (p.state || 'idle') !== 'result' || this.done) return false;
    const rest = (q) => JSON.stringify({ ...q, stages: undefined });
    if (rest(p) !== rest(this.p)) return false;
    const had = this.p.stages, has = p.stages;
    if (JSON.stringify(had ?? null) === JSON.stringify(has ?? null)) return true;
    if (had || this.reducedMotion || !this.geo.chain || !has || ![has.f_dir, has.eta_t, has.eta_prop].every(fin)) return false;
    this.p = { ...p };
    this.chainOn = true;
    this.stg = { f_dir: clamp(has.f_dir, 0, 1), eta_t: clamp(has.eta_t, 0, 1), eta_prop: clamp(has.eta_prop, 0, 1), eta_chip: fin(has.eta_chip) ? has.eta_chip : null };
    this.accD = 0.5; this.accT = 0.5; this.accP = 0.5;
    this.nFwd = 0; this.nBwd = 0; this.nTaper = 0; this.nChip = 0;
    this.chainBase = { inMode: this.inMode, emitted: this.emitted };
    this.elStages.hidden = false;
    this.el.dataset.chain = '1';
    this._counter();
    this.stage.requestRender();
    return true;
  }

  toggle() {
    if (this.done) { this.set(this.p); return; }
    this._paused = !this._paused;
    this._sync();
  }

  get active() { return this.state !== 'idle' && !this.reducedMotion && !this.done && !this._paused && document.visibilityState !== 'hidden'; }

  _sync() {
    const on = this.active;
    if (on && !this._ticking) { this._ticking = true; this._remove = this.stage.addAnimator(this._tick); }
    else if (!on && this._ticking) { this._ticking = false; this._remove?.(); }
    this.btn.textContent = this.done ? 'replay' : this._paused ? 'play' : 'pause';
    this.el.dataset.running = on ? '1' : '0';
  }

  _counter() {
    if (this.state !== 'result') { this.elCount.textContent = `${this.emitted} pulses so far`; return; }
    if (this.chainOn) this._stagesText();
    this.elCount.textContent = this.reducedMotion ? `static frame: ${Math.round(this.beta * 10)} of 10 photons drawn in the mode`
      : `emitted ${this.emitted} · ${this.p.betaShort || 'into the mode'} ${this.inMode}${this.done ? ' · run complete' : ''}`;
  }

  /** Per-stage counter lines: the stated probability and the photons that passed each stage so far (or per 100, static). */
  _stagesText() {
    const t = this.stg, L = this.geo.chain.labels || {};
    const stat = this.reducedMotion;
    const exp = (x) => Math.round(x * N_RUN);
    const base = this.chainBase || { inMode: 0, emitted: 0 };     // stages that arrived mid-run count from their arrival
    const nIn = stat ? exp(this.beta) : this.inMode - base.inMode;
    const nF = stat ? exp(this.beta * t.f_dir) : this.nFwd;
    const nT = stat ? exp(this.beta * t.f_dir * t.eta_t) : this.nTaper;
    const nC = stat ? exp(this.beta * t.f_dir * t.eta_t * t.eta_prop) : this.nChip;
    const line = (k, txt) => `<div class="v3-em-stage" data-stage="${k}">${txt}</div>`;
    const etaChip = t.eta_chip ?? t.f_dir * t.eta_t * t.eta_prop;
    this.elStages.innerHTML = [
      line('fdir', `f<sub>dir</sub> = ${fmt(t.f_dir)}: ${nF} forward, ${nIn - nF} backward (of ${nIn} ${L.beam || 'in the mode'})`),
      line('eta_t', `η<sub>t</sub> = ${fmt(t.eta_t)}: ${nT} ${L.taper || 'past the taper'}`),
      line('eta_prop', `η<sub>prop</sub> = ${fmt(t.eta_prop)}: ${nC} ${L.chip || 'at the end'}`),
      line('chip', `on chip ${fmt(etaChip)} (η<sub>chip</sub> = f<sub>dir</sub> η<sub>t</sub> η<sub>prop</sub>) · ${nC} of ${stat ? N_RUN : this.emitted - base.emitted} emitted${stat ? ' (expected per 100, static frame)' : ''}`),
    ].join('');
  }

  // ---- motion
  _modePoint(o, s) {
    // s in [0, 1]: dot -> output face (first third), then along the output direction
    const a = this.geo.dot, b = o.from;
    const k = 0.3;
    if (s < k) return a.clone().lerp(b, s / k);
    return b.clone().addScaledVector(o.dir, ((s - k) / (1 - k)) * o.len);
  }

  _emit() {
    this.emitted += 1;
    this.acc += this.beta;
    const toMode = this.acc >= 1 - 1e-9;
    if (toMode) { this.acc -= 1; this.inMode += 1; }
    const outs = this.geo.outputs;
    if (this.parts.length >= POOL) this.parts.shift();
    if (toMode && this.chainOn) {
      this.parts.push(this._chainPhoton());
    } else if (toMode) {
      this.parts.push({ mode: outs[(this.inMode - 1) % outs.length], s: 0, age: 0, life: PHOTON_FLIGHT_S });
    } else {
      const u = this.rnd() * 2 - 1, phi = this.rnd() * Math.PI * 2, q = Math.sqrt(1 - u * u);
      const dir = new THREE.Vector3(q * Math.cos(phi), u, q * Math.sin(phi));
      this.parts.push({ dir, age: 0, life: PHOTON_FLIGHT_S * 0.8, dist: this.geo.U * 0.45 });
    }
    if (this.state === 'result' && this.emitted >= N_RUN) this.lastEmit = true;
  }

  /** One guided photon through the chain: direction by f_dir, then the taper (eta_t), then the chip run (eta_prop). */
  _chainPhoton() {
    const c = this.geo.chain, t = this.stg;
    this.accD += t.f_dir;
    const fwd = this.accD >= 1 - 1e-9;
    if (fwd) { this.accD -= 1; this.nFwd += 1; } else this.nBwd += 1;
    if (!fwd) return { path: c.bwd, age: 0, life: CHAIN_FLIGHT_S * (c.bwd.total / c.fwd.total) + 0.25, stop: 1, lost: false };
    this.accT += t.eta_t;
    const pastT = this.accT >= 1 - 1e-9;
    if (!pastT) return { path: c.fwd, age: 0, life: CHAIN_FLIGHT_S, stop: rangeFrac(c.fwd, c.taper.from, c.taper.to, 0.25 + 0.5 * this.rnd()), lost: true };
    this.accT -= 1; this.nTaper += 1;
    this.accP += t.eta_prop;
    const pastP = this.accP >= 1 - 1e-9;
    if (!pastP) return { path: c.fwd, age: 0, life: CHAIN_FLIGHT_S, stop: rangeFrac(c.fwd, c.chip.from, c.chip.to, 0.1 + 0.8 * this.rnd()), lost: true };
    this.accP -= 1;
    return { path: c.fwd, age: 0, life: CHAIN_FLIGHT_S, stop: 1, lost: false, arrive: c.fwd.cum[c.coupler] / c.fwd.total };
  }

  _step(dt) {
    if (!this.active) return false;
    this.t += dt;
    const cyc = Math.floor(this.t / this.periodD);
    const tc = this.t - cyc * this.periodD;
    if (cyc !== this.cycle && !this.lastEmit) {
      this.cycle = cyc;
      this.arrived = false;
      this.emitAt = null;
    }
    // pump pulse flight (src -> dot)
    const flight = Math.min(0.32, this.periodD * 0.35);
    const pulseOn = !this.lastEmit && tc < flight;
    this.pulse.visible = pulseOn;
    if (pulseOn) this.pulse.position.copy(this.pump.src).lerp(this.pump.end, tc / flight);
    if (!this.lastEmit && !this.arrived && tc >= flight) {
      this.arrived = true;
      this.tArr = this.t;
      // emission delay ~ Exp(tauD), kept inside the cycle
      this.emitAt = this.t + Math.min(-Math.log(1 - this.rnd() * 0.999) * this.tauD, this.periodD - flight - 0.02);
      if (this.state === 'running') this.emitted += 1;
    }
    if (this.emitAt != null && this.t >= this.emitAt) { this.emitAt = null; if (this.state === 'result') this._emit(); else this._emitGeneric(); this._counter(); }
    // dot glow: exp(-(t - t_arrival)/tau)
    const ga = this.tArr != null ? Math.exp(-(this.t - this.tArr) / this.tauD) : 0;
    this.flash.material.opacity = 0.08 + 0.85 * ga;
    this.flash.scale.setScalar(0.7 + 0.6 * ga);
    this._drawParts(dt);
    if (this.lastEmit && !this.parts.length && ga < 0.02) {
      this.done = true;
      this.lastEmit = false;
      this.flash.material.opacity = 0.08;
      this._counter();
      this._sync();
      return false;
    }
    return true;
  }

  _emitGeneric() {
    // progress feedback: photons fan into the mode and out to free space, no stated split
    if (this.parts.length >= POOL) this.parts.shift();
    if (this.rnd() < 0.5) this.parts.push({ mode: this.geo.outputs[0], s: 0, age: 0, life: PHOTON_FLIGHT_S });
    else {
      const u = this.rnd() * 2 - 1, phi = this.rnd() * Math.PI * 2, q = Math.sqrt(1 - u * u);
      this.parts.push({ dir: new THREE.Vector3(q * Math.cos(phi), u, q * Math.sin(phi)), age: 0, life: PHOTON_FLIGHT_S * 0.8, dist: this.geo.U * 0.45 });
    }
  }

  _drawParts(dt) {
    const M = this._M || (this._M = new THREE.Matrix4());
    const Q = this._Q || (this._Q = new THREE.Quaternion());
    const Sc = this._S || (this._S = new THREE.Vector3());
    const C = this._C || (this._C = new THREE.Color());
    for (let i = this.parts.length - 1; i >= 0; i--) {
      const p = this.parts[i];
      p.age += dt;
      if (p.path) {
        const f = p.age / p.life;
        if (p.arrive != null && !p.counted && f >= p.arrive) { p.counted = true; this.nChip += 1; this._counter(); }
        if (f >= p.stop) {
          if (p.lost) {
            // scattered at the taper or along the chip run: a free-space photon from that point
            const u = this.rnd() * 2 - 1, phi = this.rnd() * Math.PI * 2, q = Math.sqrt(1 - u * u);
            this.parts[i] = { origin: pathPoint(p.path, p.stop), dir: new THREE.Vector3(q * Math.cos(phi), Math.abs(u) * 0.8 + 0.2, q * Math.sin(phi)), age: 0, life: PHOTON_FLIGHT_S * 0.7, dist: this.geo.U * 0.25 };
            continue;
          }
          this.parts.splice(i, 1);
        }
        continue;
      }
      if (p.age >= p.life) this.parts.splice(i, 1);
    }
    this.spr.count = this.parts.length;
    this.parts.forEach((p, i) => {
      const f = p.age / p.life;
      let pos;
      const guided = !!(p.mode || p.path);
      if (p.path) pos = pathPoint(p.path, Math.min(f, p.stop));
      else if (p.mode) pos = this._modePoint(p.mode, f);
      else pos = (p.origin || this.geo.dot).clone().addScaledVector(p.dir, f * p.dist);
      const a = guided ? 1 - 0.35 * f : (1 - f) * 0.8;
      M.compose(pos, Q, Sc.setScalar(guided ? 1 : 0.75));
      this.spr.setMatrixAt(i, M);
      const c = guided ? this.rgbMode : this.rgbFree;
      this.spr.setColorAt(i, C.setRGB(c[0] * a * 1.5, c[1] * a * 1.5, c[2] * a * 1.5));
    });
    this.spr.instanceMatrix.needsUpdate = true;
    if (this.spr.instanceColor) this.spr.instanceColor.needsUpdate = true;
  }

  /** prefers-reduced-motion: one frame that states the split (10 photons, round(10 beta) in the mode). */
  _staticFrame() {
    this.parts.length = 0;
    this.pulse.visible = false;
    this.flash.material.opacity = 0.55;
    this.flash.scale.setScalar(1);
    if (this.state !== 'result') { this.spr.count = 0; return; }
    const n = 10, nIn = Math.round(this.beta * n);
    const c = this.chainOn ? this.geo.chain : null;
    for (let i = 0; i < n; i++) {
      if (i < nIn && c) {
        // static chain: photons spread along the forward and backward paths (the counters state the split)
        const f = 0.08 + 0.84 * ((i + 0.5) / Math.max(1, nIn));
        this.parts.push({ path: i % 3 === 2 ? c.bwd : c.fwd, age: f * CHAIN_FLIGHT_S, life: CHAIN_FLIGHT_S, stop: 1, lost: false });
      } else if (i < nIn) this.parts.push({ mode: this.geo.outputs[i % this.geo.outputs.length], age: (0.12 + 0.8 * (i / Math.max(1, nIn))) * PHOTON_FLIGHT_S, life: PHOTON_FLIGHT_S });
      else {
        const k = i - nIn, m = Math.max(1, n - nIn);
        const phi = (k / m) * Math.PI * 2 + 0.4, u = 0.35 * Math.sin(k * 2.1);
        const q = Math.sqrt(1 - u * u);
        this.parts.push({ dir: new THREE.Vector3(q * Math.cos(phi), u, q * Math.sin(phi)), age: 0.55 * PHOTON_FLIGHT_S * 0.8, life: PHOTON_FLIGHT_S * 0.8, dist: this.geo.U * 0.45 });
      }
    }
    this._drawParts(0);
  }

  info() {
    return {
      state: this.state, beta: this.p.beta ?? null, head: this.elHead.textContent, count: this.elCount.textContent, scale: this.elScale.textContent,
      emitted: this.emitted, inMode: this.inMode, ticking: this._ticking, done: !!this.done, tauD: this.tauD ?? null, periodD: this.periodD ?? null,
      dot: this.geo.dot.toArray(), outputs: this.geo.outputs.length, defaultPath: this.geo.byDefault,
      chain: this.chainOn ? { ...this.stg, fwd: this.nFwd, bwd: this.nBwd, taper: this.nTaper, chip: this.nChip, stages: this.elStages.textContent } : null,
    };
  }

  dispose() {
    document.removeEventListener('visibilitychange', this._onVis);
    if (this._ticking) this._remove?.();
    this._ticking = false;
    this.el.remove();
    this.group.removeFromParent();
    for (const m of [this.flash, this.pulse, this.spr]) { m.geometry.dispose(); m.material.dispose(); }
    this.spr.dispose?.();
    this.parts.length = 0;
  }
}
