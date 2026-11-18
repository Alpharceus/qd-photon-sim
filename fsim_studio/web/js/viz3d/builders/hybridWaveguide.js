// III-V nanobeam on a SiN / thin-film LN / LN-on-SiN chip (composed device / structure hybrid_waveguide).
// World axes: x across the guide, y up (y = 0 is the top of the buried oxide, the mode solver's frame), the guide runs
// along +z towards the out-coupler.  The cross-section (box oxide, SiN strip, bonding oxide, LN film or rib, III-V beam)
// is the one the mode solver paints (descriptor `rects`, true scale: 1 world unit = 1 um).  Lengths along the guide are
// compressed display defaults [A] (beam behind / in front of the dot, taper, chip run, out-coupler); the labels give the
// true taper and chip lengths.  The dot sits at the beam centre (the A_eff evaluation point).
//
// Chain (wg-ui-2): built.emission hands core/emission.js two guided paths (forward: dot -> beam -> taper -> chip guide ->
// out-coupler -> off the chip; backward: dot -> back end of the beam) and the two loss points (taper, chip run), so the
// animator can split each photon by beta, f_dir, eta_t and eta_prop (numbers from the run, never from here).
// Coupling OFF (counterfactual, g -> 0): the chip chain greys out with a 300 ms crossfade, without a scene rebuild
// (built.patch accepts a descriptor that differs only in the coupling value).
import * as THREE from 'three';
import { layerMaterial, glowMaterial, outline, box, fatLine, breakMark, nice } from './common.js';
import { lambdaToRGB } from '../core/colormap.js';
import { composeTag, composeDot, composeView } from './micropillar.js';

// Material palette (visually distinct, labelled): the enclosure stays dark, so tints are muted but separable.
const MAT = {
  SiO2: { color: 0x7f93a8, opacity: 0.22, name: 'SiO₂' },
  Si3N4: { color: 0x3fa39a, opacity: 1, name: 'Si₃N₄' },
  LN: { color: 0x9b6fc4, opacity: 1, name: 'LiNbO₃' },
  GaAs: { color: 0xc98a3b, opacity: 1, name: 'GaAs' },
  InP: { color: 0xb3a13c, opacity: 1, name: 'InP' },
};
const FADE_MS = 300;
const GREY = new THREE.Color(0x4a4e55);

function matKey(m) {
  const s = String(m || '');
  if (s.startsWith('LN')) return 'LN';
  if (s.startsWith('Si3N4')) return 'Si3N4';
  if (s.startsWith('SiO2')) return 'SiO2';
  if (s.startsWith('InP')) return 'InP';
  if (s.startsWith('GaAs')) return 'GaAs';
  return 'SiO2';
}

function solidMat(key, clip, { opacity = null } = {}) {
  const p = MAT[key];
  const op = opacity ?? p.opacity;
  const m = layerMaterial(op < 1 ? 'oxide' : 'core', { clip, opacity: op });
  m.color.setHex(p.color);
  if (op < 1) { m.depthWrite = false; m.side = THREE.DoubleSide; }
  return m;
}

// Box whose x half-width shrinks linearly from w0 (at -d/2) to w1 (at +d/2): the linear width taper.
function taperBox(w0, w1, h, d, mat, [x, y, z]) {
  const g = new THREE.BoxGeometry(w0, h, d, 1, 1, 8);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const f = (p.getZ(i) + d / 2) / d;
    p.setX(i, p.getX(i) * (1 - f + f * (w1 / w0)));
  }
  p.needsUpdate = true;
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat);
  m.position.set(x, y, z);
  return m;
}

const stripKey = (spec) => {
  const g = { ...(spec.geometry || {}) };
  delete g.coupling;
  const src = { ...(spec.geometry_src || {}) };
  delete src.coupling;
  return JSON.stringify([spec.variant, spec.title, spec.material_kind, g, src, spec.scalars, spec.drive]);
};

export function buildHybridWaveguide(spec, ctx) {
  const { stage, hud, labels, reducedMotion } = ctx;
  const g = spec.geometry;
  const clip = stage.clipPlane;
  const tg = (k) => composeTag(spec, k);
  const lam = g.lambda_nm;
  const { rgb, falseColour, colourNote, colourSuffix } = lambdaToRGB(lam);
  const um = (v) => v;                    // 1 world unit = 1 um (cross-section true scale)
  const nm = (v) => v / 1000;
  const Z = 0.62;                         // display compression along the guide (world per um of drawn length)
  const root = new THREE.Group();
  root.name = 'hybrid-waveguide';

  // ---- z layout (world)
  const zb = -um(g.beam_back_um) * Z;                         // back end of the III-V beam
  const zt0 = um(g.beam_front_um) * Z;                        // taper start
  const zt1 = zt0 + um(g.taper_drawn_um) * Z;                  // taper tip
  const zc0 = zt1 + um(g.chip_drawn_um) * Z;                   // out-coupler start
  const zc1 = zc0 + um(g.coupler_um) * Z;                      // chip end
  const z0 = zb - 0.6, zLen = zc1 - z0, zMid = (z0 + zc1) / 2;
  const X = um(g.lateral_um);
  const boxT = um(g.box_um);
  const yTop = nm(g.y_top_nm), yDot = nm(g.dot_y_nm);
  const wB = nm(g.w_beam_nm), tB = nm(g.t_beam_nm), wTip = Math.min(nm(g.w_tip_nm), wB * 0.98);
  const beamKey = matKey(g.beam_material);

  // chain members (greyed when the coupling is off): {mat, base color, base opacity, kind}
  const chain = [];
  const addChain = (obj, kind) => {
    obj.traverse((o) => {
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        if (!m || chain.some((c) => c.m === m)) continue;
        chain.push({ m, color: m.color ? m.color.clone() : null, opacity: m.opacity, transparent: m.transparent, kind });
      }
    });
  };

  // ---- buried oxide
  const boxM = solidMat('SiO2', clip, { opacity: 0.5 });
  boxM.color.setHex(0x5c6b7c);
  const boxMesh = box(2 * X, boxT, zLen, boxM, [0, -boxT / 2, zMid]);
  outline(boxMesh, { clip, opacity: 0.25 });
  stage.addPickable(boxMesh, { title: 'buried oxide', tag: 'A', rows: [['material', 'SiO₂'], ['drawn thickness', `${nice(g.box_um)} µm`]], note: 'semi-infinite in the mode solve; drawn thickness is a display default' });
  root.add(boxMesh);
  root.add(breakMark([-X, -boxT, z0 + 0.01], [X, -boxT, z0 + 0.01], 0.05, [0, 1, 0], 9));

  // ---- chip layers from the solver's rectangles (in paint order)
  const chipParts = [];
  let chipCoreY = yTop / 2;
  for (const r of g.rects || []) {
    if (r.name === 'box') continue;
    const key = matKey(r.material);
    const x0 = r.infinite ? -X : Math.max(nm(r.x0), -X), x1 = r.infinite ? X : Math.min(nm(r.x1), X);
    const y0 = nm(r.y0), y1 = nm(r.y1);
    const isClad = key === 'SiO2';
    const m = solidMat(key, clip, isClad ? { opacity: 0.18 } : {});
    const mesh = box(x1 - x0, y1 - y0, zLen, m, [(x0 + x1) / 2, (y0 + y1) / 2, zMid]);
    if (!isClad) outline(mesh, { clip, opacity: 0.3 });
    const what = { sin: 'SiN strip', ln: r.infinite ? 'LN film' : 'LN rib', ox: 'planarising / bonding oxide' }[r.name] || r.name;
    stage.addPickable(mesh, { title: what, tag: tg(r.name === 'sin' ? 't_sin_nm' : r.name === 'ln' ? 't_ln_nm' : 't_gap_nm'),
      rows: [['material', MAT[key].name + (key === 'LN' ? ` (${g.ln_cut}-cut)` : '')], ['width', r.infinite ? 'film (whole chip)' : `${nice(r.x1 - r.x0, 4)} nm`], ['thickness', `${nice(r.y1 - r.y0, 4)} nm`]],
      note: 'the cross-section the mode solver paints, true scale' });
    root.add(mesh);
    if (!isClad && !r.infinite) { chipParts.push(mesh); chipCoreY = (y0 + y1) / 2; }
  }
  // the guided chip mode sits in the strip / rib; a film-only stack: the film centre
  if (!chipParts.length) {
    const ln = (g.rects || []).find((r) => r.name === 'ln');
    if (ln) chipCoreY = nm((ln.y0 + ln.y1) / 2);
  }

  // ---- III-V beam: full width behind and in front of the dot, then the linear width taper
  const beamM = solidMat(beamKey, clip);
  beamM.emissive = new THREE.Color(0x2a1a06); beamM.emissiveIntensity = 0.4;
  const beam = box(wB, tB, zt0 - zb, beamM, [0, yTop + tB / 2, (zb + zt0) / 2]);
  outline(beam, { clip, opacity: 0.4 });
  const beamInfo = { title: `${g.beam_material} nanobeam`, tag: tg('w_beam_nm'), rows: [['width', `${nice(g.w_beam_nm, 4)} nm`], ['thickness', `${nice(g.t_beam_nm, 4)} nm`], ['host of the dot', g.beam_material]], note: 'bonded / transfer-printed on the chip surface; drawn length is a display default' };
  stage.addPickable(beam, beamInfo);
  root.add(beam);
  const taperM = solidMat(beamKey, clip);
  const taper = taperBox(wB, wTip, tB, zt1 - zt0, taperM, [0, yTop + tB / 2, (zt0 + zt1) / 2]);
  outline(taper, { clip, opacity: 0.4 });
  stage.addPickable(taper, { title: 'adiabatic taper', tag: tg('L_taper_um'), rows: [['width', `${nice(g.w_beam_nm, 4)} → ${nice(g.w_tip_nm, 4)} nm`], ['length (true)', `${nice(g.L_taper_um, 4)} µm`], ['mode', g.eta_t_mode === 'computed' ? 'computed (supermode gap, Landau-Zener)' : 'entered efficiency']], note: 'drawn compressed along the guide' });
  root.add(taper);
  addChain(taper, 'solid');

  // ---- guided-mode glows: in the beam (both directions) and in the chip guide (forward)
  const tube = (r, len, zc, y, op) => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 32, 1, true), glowMaterial(rgb, { opacity: op }));
    m.rotation.x = Math.PI / 2;
    m.position.set(0, y, zc);
    m.material.clippingPlanes = [clip];
    stage.markBloom(m);
    return m;
  };
  const rBeam = Math.max(Math.min(wB, tB) * 0.42, 0.04);
  const beamTube = tube(rBeam, zt0 - zb, (zb + zt0) / 2, yDot, 0.16);
  root.add(beamTube);
  addChain(beamTube, 'glow');
  const chipW = chipParts.length ? Math.min(...chipParts.map((p) => p.geometry.parameters.width)) : wB * 2;
  const rChip = Math.max(chipW * 0.32, 0.08);
  const chipTube = tube(rChip, zc0 - zt0, (zt0 + zc0) / 2, chipCoreY, 0.1);
  stage.addPickable(chipTube, { title: 'chip guided mode', tag: 'DR', rows: [['propagation', `${nice(g.L_chip_mm, 4)} mm at ${nice(g.alpha_dB_cm, 3)} dB/cm`]], note: 'glow, not a field profile: the mode-profile panel shows |E|² from the solver' });
  root.add(chipTube);
  addChain(chipTube, 'glow');
  for (const p of chipParts) addChain(p, 'solid');

  // ---- out-coupler at the chip end (grating teeth over the guide)
  const coupler = new THREE.Group();
  const nTeeth = 9, pitch = (zc1 - zc0) / nTeeth;
  const cm = new THREE.MeshPhysicalMaterial({ color: 0xd7c38a, metalness: 0.5, roughness: 0.45, clippingPlanes: [clip] });
  const yC = chipParts.length ? Math.max(...chipParts.map((p) => p.position.y + p.geometry.parameters.height / 2)) : yTop;
  for (let i = 0; i < nTeeth; i++) {
    const t = box(Math.max(chipW, 0.4) * 1.6, 0.05, pitch * 0.5, cm, [0, yC + 0.025, zc0 + (i + 0.5) * pitch]);
    coupler.add(t);
  }
  stage.addPickable(coupler.children[4], { title: 'out-coupler / mesh input', tag: tg('eta_coupler_out'), rows: [['η coupler', nice(g.eta_coupler_out, 3)]], note: g.eta_coupler_out >= 1 ? 'on-chip readout: the photon is counted at the mesh input (coupler efficiency 1)' : 'grating drawn as an illustration; its efficiency is the entered number' });
  root.add(coupler);
  addChain(coupler, 'solid');

  // ---- back mirror (f_dir mirror mode)
  if (g.f_dir_mode === 'mirror') {
    const mir = box(wB * 1.3, tB * 1.3, 0.04, new THREE.MeshPhysicalMaterial({ color: 0xa8832f, metalness: 0.7, roughness: 0.5, clippingPlanes: [clip] }), [0, yDot, zb - 0.02]);
    stage.addPickable(mir, { title: 'back mirror', tag: tg('mirror_R'), rows: [['R', nice(g.mirror_R, 3)]] });
    root.add(mir);
  }

  // ---- the dot
  composeDot(stage, root, rgb, [0, yDot, 0], Math.max(nm(g.dot_r_nm) * 2, 0.03),
    { title: 'quantum dot', tag: 'A', rows: [['emission', `${nice(lam, 4)} nm${colourSuffix}`], ['host', g.beam_material], ['position', 'beam centre (A_eff point)']], note: 'drawn size is a display default' });

  // ---- breaks along the chip run
  const zBreak = (zt1 + zc0) / 2;
  for (const s of [-0.12, 0.12]) root.add(breakMark([-X, 0.005, zBreak + s], [X, 0.005, zBreak + s], 0.04, [0, 0, 1], 12));

  // ---- labels (TeX through richText)
  const xr = X + 0.15;
  const off = Number(g.coupling) !== 1;
  labels.add(root, [wB / 2 + 0.05, yTop + tB + 0.08, zb * 0.5], `${g.beam_material} nanobeam ${nice(g.w_beam_nm, 4)} × ${nice(g.t_beam_nm, 4)} nm`, { tag: tg('w_beam_nm'), priority: 92, sub: 'the dot’s host; true-scale cross-section' });
  labels.add(root, [-0.05, yDot, 0], `dot · ${nice(lam, 4)} nm`, { tag: 'A', anchor: 'right', priority: 95, sub: falseColour ? colourNote : 'emission wavelength' });
  labels.add(root, [wB / 2 + 0.1, yTop + tB, (zt0 + zt1) / 2], `taper ${nice(g.w_beam_nm, 4)} → ${nice(g.w_tip_nm, 4)} nm over ${nice(g.L_taper_um, 4)} µm`, { tag: tg('L_taper_um'), priority: 85, sub: 'adiabatic transfer into the chip mode (drawn compressed)' });
  // the engine's resolved profile ('auto': rib on tfln, film on ln_on_sin); the mapping below is the fallback for an old descriptor
  const lnProf = g.ln_profile_resolved || (g.ln_profile === 'auto' ? (g.platform === 'tfln' ? 'rib' : 'film') : g.ln_profile);
  const chipName = g.platform === 'sin' ? `Si₃N₄ strip ${nice(g.w_sin_nm, 4)} × ${nice(g.t_sin_nm, 4)} nm`
    : g.platform === 'tfln' ? `LiNbO₃ ${lnProf === 'rib' ? 'rib' : 'film'} ${nice(g.t_ln_nm, 4)} nm (${g.ln_cut}-cut)`
    : `LiNbO₃ ${lnProf === 'rib' ? 'rib' : 'film'} ${nice(g.t_ln_nm, 4)} nm on Si₃N₄ ${nice(g.w_sin_nm, 4)} × ${nice(g.t_sin_nm, 4)} nm`;
  labels.add(root, [xr, chipCoreY, zBreak - 1.2], chipName, { tag: tg(g.platform === 'tfln' ? 't_ln_nm' : 'w_sin_nm'), priority: 88, sub: g.has_ln ? 'electro-optic layer in the mode: the LN share is in the numbers panel' : 'chip guide' });
  labels.add(root, [0, yTop + 0.55, zBreak], `break: chip run ${nice(g.L_chip_mm, 4)} mm at ${nice(g.alpha_dB_cm, 3)} dB/cm`, { tag: tg('L_chip_mm'), anchor: 'center', priority: 70 });
  labels.add(root, [xr * 0.5, yC + 0.1, (zc0 + zc1) / 2], g.eta_coupler_out >= 1 ? 'mesh input (on-chip readout)' : `out-coupler, $\\eta$ ${nice(g.eta_coupler_out, 3)}`, { tag: tg('eta_coupler_out'), priority: 75, sub: g.eta_coupler_out >= 1 ? 'grating drawn as the chip port' : 'entered coupler efficiency' });
  labels.add(root, [-X - 0.1, -boxT / 2, zMid * 0.6], 'buried oxide SiO₂', { tag: 'A', anchor: 'right', priority: 30, sub: 'semi-infinite in the solve' });
  if (g.cladding === 'SiO2') labels.add(root, [-X - 0.1, yTop + 0.3, zMid * 0.3], 'SiO₂ top cladding', { tag: tg('cladding'), anchor: 'right', priority: 20 });

  // ---- coupling state: greyed chip chain with a 300 ms crossfade, a HUD switch bound to the composer's param
  let fade = off ? 0 : 1, target = fade, coupled = !off;
  const applyFade = (f) => {
    for (const c of chain) {
      if (c.kind === 'glow') { c.m.opacity = c.opacity * f; continue; }
      if (c.color) c.m.color.copy(GREY).lerp(c.color, f);
      const op = c.opacity * (0.55 + 0.45 * f);
      c.m.transparent = c.transparent || op < 1;
      c.m.opacity = op;
    }
  };
  applyFade(fade);
  let removeAnim = null;
  const setCoupled = (on, instant = false) => {
    coupled = !!on;
    target = coupled ? 1 : 0;
    if (instant || reducedMotion) { fade = target; applyFade(fade); stage.requestRender(); return; }
    if (removeAnim) return;
    let t0 = null;
    const from = fade;
    removeAnim = stage.addAnimator((dt, now) => {
      if (t0 === null) t0 = now;
      const k = Math.min(1, (now - t0) / FADE_MS);
      fade = from + (target - from) * (k * k * (3 - 2 * k));
      applyFade(fade);
      if (k >= 1) { fade = target; applyFade(fade); const r = removeAnim; removeAnim = null; r?.(); return false; }
      return true;
    });
  };
  const ctl = hud.group('coupling');
  ctl.classList.add('v3-coupling');
  ctl.dataset.coupling = coupled ? 'on' : 'off';
  let seg = null;
  if (ctx.actions?.setCoupling) {
    seg = hud.toggle(ctl, [[1, 'ON'], [0, 'OFF']], coupled ? 1 : 0, (v) => ctx.actions.setCoupling(v === 1));
    seg.title = 'Coupling ON / OFF (OFF: counterfactual, same dot with no guided-mode coupling)';
  } else {
    const chip = document.createElement('span');
    chip.className = 'v3-ctl-label v3-coupling-state';
    chip.textContent = coupled ? 'ON' : 'OFF';
    ctl.appendChild(chip);
  }
  const syncSeg = () => {
    ctl.dataset.coupling = coupled ? 'on' : 'off';
    if (seg) for (const b of seg.querySelectorAll('button')) b.setAttribute('aria-pressed', String((b.textContent === 'ON') === coupled));
    const st = ctl.querySelector('.v3-coupling-state');
    if (st) st.textContent = coupled ? 'ON' : 'OFF';
  };

  // ---- emission paths for core/emission.js
  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const zCo = (zc0 + zc1) / 2;
  const fwd = [V(0, yDot, 0), V(0, yDot, zt0), V(0, chipCoreY, zt1), V(0, chipCoreY, zCo), V(0, chipCoreY + 2.4, zCo + 1.2)];
  const bwd = [V(0, yDot, 0), V(0, yDot, zb), V(0, yDot, zb - 2.2)];
  const emission = {
    dot: { pos: V(0, yDot, 0), r: Math.max(nm(g.dot_r_nm) * 2, 0.03) },
    outputs: [{ from: V(0, yDot, zt0), dir: V(0, 0, 1), len: zc0 - zt0 }, { from: V(0, yDot, zb), dir: V(0, 0, -1), len: 2.2 }],
    guided: true,
    chain: {
      fwd, bwd,
      taper: { from: 1, to: 2 },          // segment indices of fwd where the taper loss happens
      chip: { from: 2, to: 3 },           // where the propagation loss happens
      coupler: 3,                          // index of the out-coupler point (arrival = on chip)
      labels: { beam: 'into the beam mode', taper: 'past the taper', chip: 'at the out-coupler' },
    },
  };

  const c = [0, yTop * 0.5, (zb + zc1) / 2];
  const main = composeView(c, [0.78, 0.5, 0.62], 11.5);
  const bm = (name, vw, cut) => ({ name, pos: vw.pos, target: vw.target, cut, mag: false });
  const cutMax = X * 1.05;
  return {
    root,
    defaultView: main,
    bookmarks: [
      bm('Chip', main, cutMax),
      bm('Cross-section', composeView([0, yTop * 0.6, 0], [0.04, 0.12, 1], 3.6), cutMax),
      bm('Taper', composeView([0, yTop, (zt0 + zt1) / 2], [0.9, 0.55, 0.15], 4.2), cutMax),
      bm('Side cut-away', composeView([0, yTop * 0.5, (zb + zc1) / 2], [1, 0.12, 0.05], 10), 0),
    ],
    cut: { min: -X, max: cutMax },
    unitToUm: 1, worldPerUm: 1,
    readoutKeys: spec.readout_keys,
    floorBounds: null,
    emission,
    // a descriptor that differs only in the coupling value: crossfade instead of a rebuild
    patch(next) {
      if (stripKey(next) !== stripKey(spec)) return false;
      const on = Number(next.geometry?.coupling) === 1;
      spec = next;
      if (on !== coupled) setCoupled(on);
      syncSeg();
      return true;
    },
    testInfo() { return { builder: 'hybrid_waveguide', coupled, fade, target, chain: chain.length, platform: g.platform }; },
  };
}
