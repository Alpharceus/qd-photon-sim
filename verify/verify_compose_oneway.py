"""Checks of the composable engine's one-way stored-photon drive (fsim_core/compose/oneway_drive.py).

The engine is compared (a) with a direct fsim_core.oneway_source call built here from the material's own level solver,
(b) with reference values obtained outside this wiring for the 15 x 5 nm InGaAsP/InP dot (coupling 289 ueV, open width
84 ueV, internal loss 1 ueV, closed leak 0.2 ueV, 1000 MHz), first with the entered refill time (fixed mode, no LO
phonons, barrier 7 nm), then with the computed hole layer (against an independent prototype) and with the one-electron
injector. Exit 0 iff every check passes.

Run:  python verify/verify_compose_oneway.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import hole_layer as hl                         # noqa: E402
from fsim_core import injector_reservoir as ir                 # noqa: E402
from fsim_core import oneway_cavity as ow                      # noqa: E402
from fsim_core import oneway_source as osm                     # noqa: E402
from fsim_core import swept_cavity as sc                       # noqa: E402
from fsim_core import turnstile as ts                          # noqa: E402
from fsim_core.compose import engine, ensure_loaded            # noqa: E402
from fsim_core.compose import registry as R                    # noqa: E402
from fsim_core.compose.spec import SOLVERS, validate_spec      # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


G, KAPPA, LEAK = 289.0, 84.0, 0.2
TAIL = 8.0 * sc.HBAR / KAPPA
FIXED = {"refill_model": "fixed", "lo_phonons": "off", "barrier_nm": 7.0,     # the model before the hole layer
         "hole_contact_ns": 0.0, "steps": "3", "hold_ps": 45.0, "injector_U_factor": 1.0}
OLD_LAYER = {"hole_contact_ns": 0.0, "layer_spacer_nm": 4.0, "layer_density_cm2": 1e12, "steps": "3", "hold_ps": 45.0,
             "injector_U_factor": 1.0}                                        # before the hole contact


def emitter(d, T):
    return R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": 5.0}, T)


def spec(T=77.0, d=15.0, drive="electrical_one_way", dp=None, st="open_cavity", sp=None, mat="ingaasp_inp", mp=None,
         solver="auto"):
    if mp is None:
        mp = {"diameter_nm": d, "height_nm": 5.0} if mat == "ingaasp_inp" else {}
    if sp is None:
        sp = {"g_ueV": G, "kappa_ueV": KAPPA} if st == "open_cavity" else {}
    return {"schema": "fsim-composed/1", "T_K": T, "material": {"kind": mat, "params": mp},
            "structure": {"kind": st, "params": sp}, "drive": {"kind": drive, "params": dp or {}},
            "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": solver}


def reference_spec(d, T, refill, mixture="quick"):
    """Fixed refill time; internal loss exactly 1 ueV: Q_closed = E_X / 1 ueV."""
    return spec(T, d, dp={"Q_closed": emitter(d, T).E_X_meV * 1000.0, "refill_ps": refill, "mixture": mixture, **FIXED})


def layer_spec(d, h, T, **dp):
    """Hole-layer mode (the default); internal loss 1 ueV."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": h}, T)
    return spec(T, mp={"diameter_nm": d, "height_nm": h}, dp={"Q_closed": em.E_X_meV * 1000.0, **OLD_LAYER, **dp})


def run(sp):
    return engine.evaluate_spec(sp)["scalars"]


def direct(d, T, refill, exact=False):
    """The same physics through the core modules only."""
    em = emitter(d, T)
    pair = osm.dot_pair(em.solved.energies, 5.0, barrier_nm=7.0, hole_gap_factor=0.5)
    width = em.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0                  # ueV
    cap = 0.35 * (width * 1e-3 + 0.6)
    if pair.tunnel_meV > cap:
        pair = osm.DotPair(**{**pair.__dict__, "tunnel_meV": cap})
    clock = osm.Clock(osm.staircase(pair, 3), hold_ps=45.0, shift_meV=10.0, shift_ps=20.0, open_rise_ps=50.0)
    cavity = ow.Cycle(g_ueV=G, kappa_out_ueV=KAPPA - 1.0, kappa_int_ueV=1.0, kappa_closed_ueV=LEAK, tail_ps=TAIL)
    p_e = osm.shell_numbers(pair.U_inj_meV, pair.inj_gap_meV, T, 2)
    p_h = osm.shell_numbers(pair.U_hh_meV, pair.hole_gap_meV, T, 6)
    bath = sc.bath(em.phonon, T, dt_ps=0.2, memory_ps=12, width_ueV=width, cutoff_meV=5.0)
    rates = osm.hop_rates(em.phonon, T, width, 0.6, 5.0)
    res = osm.run_source(bath, pair, rates, clock, cavity, refill, p_electrons=p_e, p_holes=p_h, exact_mixture=exact)
    cnt = osm.count(pair, rates, clock, p_e, p_h)
    return res.overlap, res.photons, cnt


def direct_layer(d, h, T, density, barrier, hold, injector, order="intermediate"):
    """Hole-layer mode through the core modules only: (overlap, photons, g2, layer_source or None)."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": h}, T)
    energies = dict(em.solved.energies)
    bare = osm.dot_pair(energies, h, barrier_nm=barrier, hole_gap_factor=0.5)
    width = em.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0
    cap = 0.35 * (width * 1e-3 + 0.6)
    if bare.tunnel_meV > cap:
        bare = osm.DotPair(**{**bare.__dict__, "tunnel_meV": cap})
    layer = hl.HoleLayer(density, distance_nm=h / 2.0 + 4.0 + 2.0)
    states = hl.hole_states(energies["U_hh"], bare.hole_gap_meV, h, *hl.LEVEL_ORDERS[order])
    felt = hl.density_under_dot(layer, T, injector_distance_nm=h + barrier, dot_height_nm=h,
                                transition_length_nm=states.length_nm)[2]
    under = hl.HoleLayer(felt, distance_nm=layer.distance_nm)
    pair = hl.screened_pair(bare, under, T, h, barrier)
    electrons = 1 if injector == "one" else 2
    clock = osm.Clock(osm.staircase(pair, 3, electrons), hold_ps=hold, shift_meV=10.0, shift_ps=20.0, open_rise_ps=50.0)
    modes = osm.lo_modes(osm.lateral_width_nm(bare.U_ee_meV, h), h, d, barrier)
    rates = osm.hop_rates(em.phonon, T, width, 0.6, 5.0, extra_density=hl.hop_noise(bare, under, T, h, barrier),
                          lo_modes=modes)
    if injector == "one":
        p_e, _ratio = osm.emptied_injector(bare, osm.hop_rates(em.phonon, T, width, 0.6, 5.0, lo_modes=modes), 3e-3)
    else:
        p_e = osm.shell_numbers(bare.U_inj_meV, bare.inj_gap_meV, T, 2)
    p_h = osm.shell_numbers(bare.U_hh_meV, bare.hole_gap_meV, T, 6)
    src = hl.layer_source(em.phonon, T, width, energies, h, clock, layer, level_order=order, barrier_nm=barrier,
                          tunnel_meV=bare.tunnel_meV, g_ueV=G, kappa_int_ueV=1.0, leak_ueV=LEAK, diameter_nm=d,
                          p_electrons=p_e)
    cavity = ow.Cycle(g_ueV=G, kappa_out_ueV=KAPPA - 1.0, kappa_int_ueV=1.0, kappa_closed_ueV=LEAK, tail_ps=TAIL)
    bath = sc.bath(em.phonon, T, dt_ps=0.2, memory_ps=12, width_ueV=width, cutoff_meV=5.0)
    res = osm.run_source(bath, pair, rates, clock, cavity, src.refill_ps, p_electrons=p_e, p_holes=p_h)
    cnt = osm.count(pair, rates, clock, p_e, p_h)
    kept = math.exp(-3.0 * hold / (math.exp(energies["B_e"] / (ts.KB_MEV_K * T)) / 1000.0 * 1000.0))
    return res.overlap, weighted_photons(bath, pair, rates, clock, cavity, src, p_e) * p_h[6] * kept, cnt, src


def weighted_photons(bath, pair, rates, clock, cavity, src, p_e):
    """Photons out of the cavity per cycle that starts with six holes, the line weight in the coupling."""
    weak = replace(cavity, g_ueV=cavity.g_ueV * math.sqrt(src.line_weight_eff))
    return osm.run_source(bath, pair, rates, clock, weak, src.refill_ps, p_electrons=p_e, p_holes=[0.0] * 6 + [1.0],
                          want_overlap=False).photons


def refilled(o, p1, p2, g2):
    """(p1, g2) of the core count with the block's injector refill chance counted as a second photon."""
    r = o["injector_refill"]["chance"]
    n1, n2 = p1 * (1.0 - r), p2 + r * p1
    return n1, (g2 * (p1 + 2.0 * p2) ** 2 + 2.0 * r * p1) / (n1 + 2.0 * n2) ** 2


# ------------------------------------------------------------------ 1. registry
drv = R.get("drive", "electrical_one_way")
sol = R.get("solver", "oneway")
check("1. drive electrical_one_way and solver oneway are registered, and spec.SOLVERS lists oneway",
      "electrical_one_way" in R.kinds("drive") and "oneway" in R.kinds("solver") and "oneway" in SOLVERS
      and drv.status == "ready" and "electrical_pulsed" in drv.provides,
      f"{drv.label!r}, {sol.label!r}")
bad = [p.name for p in drv.params
       if not (p.tex and p.help and p.tag and (p.choices or (p.lo is not None and p.hi is not None)))]
check("1. every drive parameter has tex, help, limits (or choices) and a tag", not bad, ", ".join(bad))
check("1. refill default is 20 ps and its help says it is assumed", drv.param("refill_ps").default == 20.0
      and "ASSUMED" in drv.param("refill_ps").help and "1911.11784" in drv.param("refill_ps").help)
for st in ("open_cavity", "micropillar", "bulk_planar"):
    rep = validate_spec(spec(st=st))
    # bulk_planar is a well-formed spec; it is refused at run time (check 4)
    check(f"1. spec with {st} validates", rep["ok"] or st == "bulk_planar",
          f"ok {rep['ok']}, solver {rep.get('solver')}, {str(rep.get('issues'))[:160]}")

# ------------------------------------------------------------------ 2. engine against the core and the references
REFS = {  # (T, refill, mixture): (overlap, photons)
    (77.0, 5.0, "quick"): (0.993, 0.832), (150.0, 5.0, "quick"): (0.988, 0.773),
    (77.0, 5.0, "exact"): (0.992, None), (150.0, 5.0, "exact"): (0.981, None),
    (77.0, 20.0, "quick"): (0.977, 0.727), (150.0, 20.0, "quick"): (0.977, 0.673),
    (77.0, 50.0, "quick"): (0.960, 0.586), (150.0, 50.0, "quick"): (0.959, 0.554),
}
runs = {}
for (T, refill, mix), (m_ref, n_ref) in REFS.items():
    s = runs[(T, refill, mix)] = run(reference_spec(15.0, T, refill, mix))
    tol = 0.008 if mix == "exact" else 0.012
    ok = abs(s["hom_I"] - m_ref) <= tol and (n_ref is None or abs(s["n_ph"] - n_ref) <= tol)
    check(f"2. 15 x 5 nm, {T:g} K, refill {refill:g} ps, {mix}: overlap/photons against the reference", ok and s["valid"],
          f"overlap {s['hom_I']:.4f} (ref {m_ref}), photons {s['n_ph']:.4f} (ref {n_ref}), valid {s['valid']}")
for d, T, mix in ((15.0, 77.0, "quick"), (15.0, 150.0, "quick"), (15.0, 77.0, "exact"), (20.0, 77.0, "quick"),
                  (20.0, 150.0, "quick")):
    refill = 5.0 if mix == "exact" else 20.0
    s = runs[(T, refill, mix)] if d == 15.0 else run(reference_spec(d, T, refill, mix))
    m, n, cnt = direct(d, T, refill, exact=mix == "exact")
    g2 = refilled(s["oneway"], cnt.p1, cnt.p2, cnt.g2)[1]
    diff = (abs(s["hom_I"] - m), abs(s["n_ph"] - n), abs(s["g2_0"] - g2))
    check(f"2. {d:g} x 5 nm, {T:g} K, {mix}: engine equals the direct oneway_source call (1e-9)", max(diff) <= 1e-9,
          f"overlap {m:.4f}, photons {n:.4f}, g2 {g2:.3g}; differences {max(diff):.2e}")

# ------------------------------------------------------------------ 3. observables
s = runs[(150.0, 20.0, "quick")]
o = s["oneway"]
check("3. reported overlap is the solver overlap (no second phonon factor)",
      s["hom_I"] == o["overlap"] and s["n_ph"] == o["photons"] and s["solver"] == "oneway",
      f"Z_phonon {s['Z_phonon']:.3f} not applied")
want = s["n_ph"] * s["eta_pol"] * s["eta_extract"]
check("3. brightness = photons x polarisation x eta_out x collection", abs(s["B_first_lens"] - want) <= 1e-12,
      f"{s['B_first_lens']:.5f} vs {want:.5f}")
check("3. p0 + p1 + p2 = 1 and eta_prep = p1 + p2", abs(o["p0"] + o["p1"] + o["p2"] - 1.0) < 1e-6
      and abs(s["eta_prep"] - (o["p1"] + o["p2"])) < 1e-12)
notes = " ".join(s["notes"])
check("3. the notes state: no such device, refill time assumed (with the measured range), hole numbers",
      "nobody has made" in notes and "refill time is an assumption (20 ps used" in notes and "15 to 160 ps" in notes
      and "0.25 photons" in notes and "P(6)" in notes)


# ------------------------------------------------------------------ 4. refusals
def refused(sp, needle):
    try:
        s = engine.evaluate_spec(sp)["scalars"]
    except ValueError as exc:                         # SolverUnavailable is a ValueError
        return needle in str(exc), str(exc)[:200]
    return False, f"ran: valid {s['valid']}"


for name, sp, needle in (
        ("structure without a cavity", spec(st="bulk_planar"), "no cavity mode"),
        ("period shorter than the cycle", spec(dp={"f_rep_MHz": 5000.0}), "longer than the period"),
        ("output not positive", spec(dp={"Q_closed": 1e4}, sp={"g_ueV": G, "kappa_ueV": 50.0}), "Q_closed"),
        ("material without charging energies", spec(mat="ingaas_gaas"), "no charging energies"),
        ("solver rate", spec(solver="rate"), "oneway"),
        ("solver jc", spec(solver="jc"), "oneway"),
        ("solver turnstile", spec(solver="turnstile"), "oneway"),
        ("solver oneway on another drive", spec(drive="electrical_pulsed", solver="oneway"), "one-way")):
    ok, det = refused(sp, needle)
    check(f"4. {name}: clean refusal", ok, det)

# ------------------------------------------------------------------ 5. validity
s = run(spec(300.0, dp=dict(FIXED)))
check("5. 300 K, 15 nm dot: flagged invalid because of the hole dwell time",
      not s["valid"] and any("sixth hole escapes" in r for r in s["invalid_reasons"]), "; ".join(s["invalid_reasons"])[:200])

# ------------------------------------------------------------------ 6. sweep
sw = engine.series(spec(dp=dict(FIXED)), "drive.Q_closed", [5e4, 2e5, 8e5], ["n_ph", "hom_I"])
n = sw["y"]["n_ph"]
check("6. sweep over Q_closed runs and the photon number rises with it", not sw["failed"] and n[0] < n[1] < n[2],
      ", ".join(f"{v:.4f}" for v in n))

# ------------------------------------------------------------------ 8. hole layer against the independent prototype
# (T, layer, hold): stored photons (equal, intermediate, hard_wall), p1, g2, overlap and photons (intermediate).
# The photons are the engine's own since it puts the line weight into the exact run (before: prototype 0.812, 0.643, 0.648)
PROTO = {(15.0, 5.0, 77.0, 1e12, 45.0): ((0.774, 0.820, 0.826), 0.990, 0.00137, 0.989, 0.755),
         (13.0, 5.0, 150.0, 1e12, 45.0): ((0.571, 0.654, 0.680), 0.956, 0.0177, 0.984, 0.510),
         (10.0, 7.0, 150.0, 2e12, 70.0): ((0.637, 0.647, 0.669), 0.915, 0.0039, 0.990, 0.544)}
layer_runs = {}
for (d, h, T, dens, hold), (stored, p1, g2, m, n) in PROTO.items():
    for order, st_ref in zip(("equal", "intermediate", "hard_wall"), stored):
        s = layer_runs[(d, h, T, order)] = run(layer_spec(d, h, T, layer_density_cm2=dens, hold_ps=hold,
                                                         level_order=order))
        o = s["oneway"]
        check(f"8. layer mode {d:g} x {h:g} nm, {T:g} K, {order}: stored photons of all hole states",
              abs(o["stored_all_states"] - st_ref) <= 0.012,
              f"{o['stored_all_states']:.4f} (ref {st_ref}), refill {o['refill_ps']:.2f} ps, valid {s['valid']}")
    s = layer_runs[(d, h, T, "intermediate")]
    o = s["oneway"]
    check(f"8. layer mode {d:g} x {h:g} nm, {T:g} K: p1, g2, overlap, photons",
          abs(o["p1"] - p1) <= 0.004 and abs(s["g2_0"] / g2 - 1.0) <= 0.05 and abs(s["hom_I"] - m) <= 0.004
          and abs(s["n_ph"] - n) <= 0.012,
          f"p1 {o['p1']:.4f} ({p1}), g2 {s['g2_0']:.5f} ({g2}), overlap {s['hom_I']:.4f} ({m}), "
          f"photons {s['n_ph']:.4f} ({n})")

# ------------------------------------------------------------------ 9. one-electron injector
HOT = dict(layer_density_cm2=2e12, barrier_nm=7.5, hold_ps=70.0, drain="level")
one = run(layer_spec(13.0, 5.0, 230.0, injector="one", **HOT))
two = run(layer_spec(13.0, 5.0, 230.0, **HOT))
check("9. 13 x 5 nm, 230 K, one electron: overlap 0.96 to 0.985, photons 0.28 to 0.40, g2 below 0.005",
      0.96 <= one["hom_I"] <= 0.985 and 0.28 <= one["n_ph"] <= 0.40 and one["g2_0"] < 0.005,
      f"overlap {one['hom_I']:.4f}, photons {one['n_ph']:.4f}, g2 {one['g2_0']:.5f}, valid {one['valid']} "
      f"{'; '.join(one['invalid_reasons'])[:100]}")
check("9. with two electrons g2 is more than 10 times larger", two["g2_0"] > 10.0 * one["g2_0"],
      f"{two['g2_0']:.4f} against {one['g2_0']:.5f}")

# ------------------------------------------------------------------ 10. engine against the core, both injectors
for (d, h, T, dens, barrier, hold, inj), s in (((13.0, 5.0, 150.0, 1e12, 8.0, 45.0, "two"),
                                               layer_runs[(13.0, 5.0, 150.0, "intermediate")]),
                                              ((13.0, 5.0, 230.0, 2e12, 7.5, 70.0, "one"), one)):
    m, n, cnt, src = direct_layer(d, h, T, dens, barrier, hold, inj)
    g2 = refilled(s["oneway"], cnt.p1, cnt.p2, cnt.g2)[1]
    diff = max(abs(s["hom_I"] - m), abs(s["n_ph"] - n), abs(s["g2_0"] - g2))
    check(f"10. layer mode, injector {inj}: engine equals the direct core calls (1e-9)", diff <= 1e-9, f"{diff:.2e}")
    check(f"10. injector {inj}: count g2 equals layer_source g2 with the hole contact off (1e-9)",
          abs(s["g2_0"] - refilled(s["oneway"], src.p1, src.p2, src.g2)[1]) <= 1e-9,
          f"{abs(s['g2_0'] - refilled(s['oneway'], src.p1, src.p2, src.g2)[1]):.2e}")
em_ = emitter(15.0, 150.0)
fx = run(spec(150.0, dp={"refill_model": "fixed", "injector": "one", "refill_ps": 20.0, "drain": "level"}))
check("10. fixed mode, injector one: runs, emptying ratio and drain note reported",
      fx["oneway"]["emptying_ratio"] > 1.0 and "through a drain level aligned with it" in " ".join(fx["notes"]),
      f"g2 {fx['g2_0']:.5f}, ratio {fx['oneway']['emptying_ratio']:.3g}")


# ------------------------------------------------------------------ 11. switches, notes, sweeps
def numbers(s):
    return s["hom_I"], s["n_ph"], s["g2_0"]


base = layer_runs[(13.0, 5.0, 150.0, "intermediate")]
off = run(layer_spec(13.0, 5.0, 150.0, lo_phonons="off"))
check("11. LO phonons give a larger g2 at 150 K", base["g2_0"] > off["g2_0"], f"{base['g2_0']:.4f} > {off['g2_0']:.4f}")
check("11. refill_ps has no effect in layer mode",
      numbers(run(layer_spec(13.0, 5.0, 150.0, refill_ps=500.0))) == numbers(base))
check("11. the layer parameters have no effect in fixed mode",
      numbers(run(spec(150.0, dp={"refill_model": "fixed", "layer_density_cm2": 5e12, "layer_spacer_nm": 8.0,
                                  "level_order": "equal"}))) == numbers(run(spec(150.0, dp={"refill_model": "fixed"}))))
n_layer, n_off = " ".join(base["notes"]), " ".join(off["notes"])
check("11. notes: computed refill time, g2 counts electrons, second electron, LO off",
      "calculated for a hole layer of 1e+12 cm^-2 behind 4 nm of InP" in n_layer
      and "no measurement of this process is known" in n_layer and "refill time is an assumption" not in n_layer
      and "g2 counts electrons" in n_layer and "thin well that a third terminal must empty" in n_layer
      and "no hole contact" in n_layer and "the layer's holes absorb" in n_layer
      and "LO phonons are switched off" in n_off and "LO phonons are switched off" not in n_layer)
o = one["oneway"]
try:
    ok = json.loads(json.dumps(o, allow_nan=False)) == o and bool(json.dumps(one))
except (TypeError, ValueError):
    ok = False
check("11. JSON round trip in layer mode; the block carries the layer, LO modes, injector and electron dwell",
      ok and o["injector"] == "one" and o["lo_phonons"] and o["layer_felt_cm2"] > 0 and o["electron_dwell_ns"] > 0
      and o["refill_model"] == "layer" and o["photons_one_state"] > 0)
for path, values, base_spec in (("drive.layer_density_cm2", [5e11, 1e12, 2e12], layer_spec(13.0, 5.0, 150.0)),
                                ("T_K", [77.0, 110.0, 150.0], spec(dp=dict(FIXED)))):
    sw = engine.series(base_spec, path, values, ["n_ph", "g2_0"])
    check(f"11. sweep over {path} runs", not sw["failed"] and all(math.isfinite(v) for v in sw["y"]["n_ph"]),
          ", ".join(f"{v:.4f}" for v in sw["y"]["n_ph"]))

# ------------------------------------------------------------------ 12. hole side
def new_layer(d, h, T, **dp):
    """Present defaults (hole contact, 1.6 nm spacer, 3e12), internal loss 1 ueV."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": h}, T)
    return spec(T, mp={"diameter_nm": d, "height_nm": h},
                dp={"Q_closed": em.E_X_meV * 1000.0, "steps": "3", "hold_ps": 45.0, "injector_U_factor": 1.0, **dp})


def new_13(**dp):
    return run(new_layer(13.0, 5.0, 150.0, **dp))


two_on = new_13()                                                                # all defaults, loss 1 ueV
o = two_on["oneway"]
em13 = R.get("material", "ingaasp_inp").build({"diameter_nm": 13.0, "height_nm": 5.0}, 150.0)
ref_abs = 0.64 * (em13.E_X_meV / 800.0) * (3e12 / 4e12)
check("12. layer absorption against the reference 0.64 ueV (4e12 cm^-2, 50 nm, 800 meV)",
      abs(o["layer_absorption_ueV"] / ref_abs - 1.0) <= 0.01, f"{o['layer_absorption_ueV']:.4f} vs {ref_abs:.4f} ueV")
lossy = run(spec(150.0, dp={"Q_closed": 5e6}))
check("12. Q_closed below the layer's own loss: validity reason with both numbers",
      not lossy["valid"] and any("less loss than the hole layer alone causes" in r for r in lossy["invalid_reasons"]))


def hole_reason(dp):
    s_ = run(new_layer(10.0, 7.0, 150.0, layer_density_cm2=2e12, hold_ps=70.0, **dp))
    return any("sixth hole escapes" in r for r in s_["invalid_reasons"]), s_


off_ = any("sixth hole escapes" in r for r in layer_runs[(10.0, 7.0, 150.0, "intermediate")]["invalid_reasons"])
fast_, s_fast = hole_reason({})
slow_, s_slow = hole_reason({"hole_contact_ns": 0.2})
check("12. sixth-hole rule, 10 x 7 nm 150 K: contact off flagged, fast contact valid, slow contact flagged",
      off_ and not fast_ and s_fast["valid"] and slow_,
      f"dwell {s_fast['oneway']['hole_dwell_ns']:.3g} ns; fast reasons {s_fast['invalid_reasons']}")
two_off = run(new_layer(13.0, 5.0, 150.0, hole_contact_ns=0.0))
FX = dict(refill_model="fixed", barrier_nm=8.0)
fx_on, fx_off = run(new_layer(13.0, 5.0, 150.0, **FX)), run(new_layer(13.0, 5.0, 150.0, hole_contact_ns=0.0, **FX))
o = fx_on["oneway"]
bare_ = osm.dot_pair(dict(em13.solved.energies), 5.0, barrier_nm=8.0, hole_gap_factor=0.5)
wid_ = em13.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0
rates_ = osm.hop_rates(em13.phonon, 150.0, wid_, 0.6, 5.0,
                       lo_modes=osm.lo_modes(osm.lateral_width_nm(bare_.U_ee_meV, 5.0), 5.0, 13.0, 8.0))
clk_ = osm.Clock(osm.staircase(bare_, 3), hold_ps=45.0, shift_meV=10.0, shift_ps=20.0, open_rise_ps=50.0)
cnt_ = osm.count(bare_, rates_, clk_, osm.shell_numbers(bare_.U_inj_meV, bare_.inj_gap_meV, 150.0, 2),
                 osm.shell_numbers(bare_.U_hh_meV, bare_.hole_gap_meV, 150.0, 6), hole_contact_ps=10.0)
check("12. fixed mode: the 10 ps contact raises g2 and the block's g2 equals count(..., hole_contact_ps=10) (1e-9)",
      fx_on["g2_0"] > fx_off["g2_0"] and abs(o["g2"] - refilled(o, cnt_.p1, cnt_.p2, cnt_.g2)[1]) <= 1e-9 and "always-on tunnel contact in 10 ps" in
      " ".join(fx_on["notes"]), f"{fx_on['g2_0']:.5f} > {fx_off['g2_0']:.5f}; difference {abs(o['g2'] - refilled(o, cnt_.p1, cnt_.p2, cnt_.g2)[1]):.2e}")
o = two_on["oneway"]
two_off = run(new_layer(13.0, 5.0, 150.0, hole_contact_ns=0.0))
slow_set = run(new_layer(13.0, 5.0, 150.0, set_ps=200.0))
check("12. set_ps changes only the cycle length", numbers(slow_set) == numbers(two_on)
      and slow_set["oneway"]["period_used_ps"] - o["period_used_ps"] == 100.0)
n_ = " ".join(two_on["notes"])
check("12. notes: hole contact, pause, absorption, electron contact",
      "the hole contact stays on (10 ps through 1.6 nm of InP)" in n_ and "pause of 100 ps" in n_.lower()
      and "the layer's holes absorb" in n_ and "no hole contact" not in n_
      and "a third terminal must empty after the fill (Fermi level 200 meV below its band edge)" in n_
      and "see drive.reservoir = one_voltage" in n_
      and "no hole contact" in " ".join(two_off["notes"]))

# ------------------------------------------------------------------ 13. drains and fill time
for T, want in ((150.0, 345.0), (230.0, 110.0), (300.0, 62.0)):
    s_ = run(new_layer(13.0, 5.0, T, injector="one", refill_model="fixed"))
    o_ = s_["oneway"]
    em_ = R.get("material", "ingaasp_inp").build({"diameter_nm": 13.0, "height_nm": 5.0}, T)
    b_ = osm.dot_pair(dict(em_.solved.energies), 5.0, barrier_nm=8.0, hole_gap_factor=0.5)
    w_ = em_.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0
    drain_ = osm.hop_rates(em_.phonon, T, w_, 0.6, 5.0,
                           lo_modes=osm.lo_modes(osm.lateral_width_nm(b_.U_ee_meV, 5.0), 5.0, 13.0, 8.0))
    p_, r_ = osm.emptied_injector(b_, drain_, 3e-3, edge_meV=18.0)
    check(f"13. edge drain, {T:g} K: emptying ratio and injector numbers",
          abs(o_["emptying_ratio"] / want - 1.0) <= 0.03 and abs(o_["emptying_ratio"] - r_) <= 1e-9 * r_
          and max(abs(a - b) for a, b in zip(o_["p_electrons"], p_[:6])) <= 1e-12 and o_["drain"] == "edge"
          and o_["edge_meV"] == 18.0, f"ratio {o_['emptying_ratio']:.1f} (ref {want:g})")
edge_stored = {}
for order, ref in (("equal", 0.565), ("intermediate", 0.579), ("hard_wall", 0.584)):
    s_ = edge_stored[order] = run(new_layer(13.0, 5.0, 230.0, injector="one", layer_density_cm2=2e12, barrier_nm=7.0,
                                            hold_ps=70.0, residue=0.0015, shift_meV=15.0, level_order=order,
                                            layer_spacer_nm=4.0, hole_contact_ns=0.0))
    v = s_["oneway"]["stored_all_states"] * 0.955
    check(f"13. edge drain, 230 K, {order}: stored x 0.955", abs(v - ref) <= 0.012, f"{v:.4f} (ref {ref})")
o_ = edge_stored["intermediate"]["oneway"]


def count_230(tunnel):
    """p1 and g2 of this case through the core only; tunnel None = the pair's own coupling."""
    em_ = R.get("material", "ingaasp_inp").build({"diameter_nm": 13.0, "height_nm": 5.0}, 230.0)
    bare_ = osm.dot_pair(dict(em_.solved.energies), 5.0, barrier_nm=7.0, hole_gap_factor=0.5)
    if tunnel is not None:
        bare_ = osm.DotPair(**{**bare_.__dict__, "tunnel_meV": tunnel})
    lay_ = hl.HoleLayer(2e12, distance_nm=2.5 + 4.0 + 2.0)
    st_ = hl.hole_states(em_.solved.energies["U_hh"], bare_.hole_gap_meV, 5.0, *hl.LEVEL_ORDERS["intermediate"])
    felt_ = hl.density_under_dot(lay_, 230.0, injector_distance_nm=12.0, dot_height_nm=5.0,
                                 transition_length_nm=st_.length_nm)[2]
    under_ = hl.HoleLayer(felt_, distance_nm=lay_.distance_nm)
    pair_ = hl.screened_pair(bare_, under_, 230.0, 5.0, 7.0)
    w_ = em_.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0
    modes_ = osm.lo_modes(osm.lateral_width_nm(bare_.U_ee_meV, 5.0), 5.0, 13.0, 7.0)
    rates_ = osm.hop_rates(em_.phonon, 230.0, w_, 0.6, 5.0,
                           extra_density=hl.hop_noise(bare_, under_, 230.0, 5.0, 7.0), lo_modes=modes_)
    pe_, _r = osm.emptied_injector(bare_, osm.hop_rates(em_.phonon, 230.0, w_, 0.6, 5.0, lo_modes=modes_), 0.0015,
                                   edge_meV=18.0)
    ck_ = osm.Clock(osm.staircase(pair_, 3, 1), hold_ps=70.0, shift_meV=15.0, shift_ps=20.0, open_rise_ps=50.0)
    return osm.count(pair_, rates_, ck_, pe_, osm.shell_numbers(bare_.U_hh_meV, bare_.hole_gap_meV, 230.0, 6))


# The reference script uses a tunnel coupling of 0.4 meV; the drive uses the pair's own 0.452 meV, which raises g2.
at_ref, own = count_230(0.4), count_230(None)
check("13. edge drain, 230 K: core at the reference's tunnel coupling 0.4 meV gives p1 and g2 of the reference",
      abs(at_ref.p1 - 0.935) <= 0.006 and abs(at_ref.g2 / 0.0015 - 1.0) <= 0.10,
      f"p1 {at_ref.p1:.4f} (0.935), g2 {at_ref.g2:.5f} (0.0015)")
own_p1, own_g2 = refilled(o_, own.p1, own.p2, own.g2)
check("13. edge drain, 230 K: the drive (pair's own coupling) gives the reference p1 and equals the core (1e-9)",
      abs(o_["p1"] - 0.935) <= 0.006 and abs(o_["p1"] - own_p1) <= 1e-9 and abs(o_["g2"] - own_g2) <= 1e-9,
      f"p1 {o_['p1']:.4f}, g2 {o_['g2']:.5f} (reference 0.0015 at 0.4 meV), tunnel {o_['tunnel_meV']:.3f} meV")
ok, det = refused(spec(dp={"fill_ps": 800.0}), "longer than the period")
check("13. period shorter than fill + cycle: refused with both numbers", ok and "fill 800 ps" in det and "(1000 ps)" in det, det)
long_fill = run(new_layer(13.0, 5.0, 150.0, fill_ps=400.0))
check("13. fill_ps changes no photon number, g2 or overlap", numbers(long_fill) == numbers(two_on))
b_ = osm.dot_pair(dict(emitter(15.0, 77.0).solved.energies), 5.0, barrier_nm=8.0, hole_gap_factor=0.5)
ok, det = refused(spec(dp={"injector": "one", "edge_meV": b_.U_inj_meV + 5.0, "injector_U_factor": 1.0}), "edge_meV")
ok = ok and f"{b_.U_inj_meV:.3g}" in det
check("13. an edge at or above U_inj is refused with both numbers", ok, det[:160])
one_edge = " ".join(edge_stored["intermediate"]["notes"])
try:
    ok = json.loads(json.dumps(o_, allow_nan=False)) == o_
except (TypeError, ValueError):
    ok = False
check("13. edge notes and JSON round trip", ok and "back gate; a design on paper" in one_edge
      and "a third terminal must empty" not in one_edge and "takes another electron from that well in" in one_edge)

# ------------------------------------------------------------------ 14. two-way hole contact, one step
def direct_contact(d, h, T, hold, factor):
    """All defaults of the drive (one step, 10 ps contact, 1.6 nm, 3e12) through the core only."""
    em_ = R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": h}, T)
    en_ = dict(em_.solved.energies)
    b_ = osm.dot_pair(en_, h, barrier_nm=8.0, hole_gap_factor=0.5, injector_U_factor=factor)
    w_ = em_.gamma_star_ns * ts.HBAR_MEV_NS * 1000.0
    cap = 0.35 * (w_ * 1e-3 + 0.6)
    if b_.tunnel_meV > cap:
        b_ = osm.DotPair(**{**b_.__dict__, "tunnel_meV": cap})
    lay_ = hl.HoleLayer(3e12, distance_nm=h / 2.0 + 1.6 + 2.0)
    st_ = hl.hole_states(en_["U_hh"], b_.hole_gap_meV, h, *hl.LEVEL_ORDERS["intermediate"])
    felt_ = hl.density_under_dot(lay_, T, injector_distance_nm=h + 8.0, dot_height_nm=h,
                                 transition_length_nm=st_.length_nm)[2]
    under_ = hl.HoleLayer(felt_, distance_nm=lay_.distance_nm)
    pair_ = hl.screened_pair(b_, under_, T, h, 8.0)
    clock = osm.Clock(osm.staircase(pair_, 1), hold_ps=hold, shift_meV=10.0, shift_ps=20.0, open_rise_ps=50.0)
    contact = osm.HoleContact(tau_ps=10.0)
    src = hl.layer_source(em_.phonon, T, w_, en_, h, clock, lay_, level_order="intermediate", barrier_nm=8.0,
                          tunnel_meV=b_.tunnel_meV, g_ueV=G, kappa_int_ueV=1.0, leak_ueV=LEAK, diameter_nm=d,
                          hole_contact=contact, injector_U_factor=factor)
    rates_ = osm.hop_rates(em_.phonon, T, w_, 0.6, 5.0, extra_density=hl.hop_noise(b_, under_, T, h, 8.0),
                           lo_modes=osm.lo_modes(osm.lateral_width_nm(b_.U_ee_meV, h), h, d, 8.0))
    cavity = ow.Cycle(g_ueV=G, kappa_out_ueV=KAPPA - 1.0, kappa_int_ueV=1.0, kappa_closed_ueV=LEAK, tail_ps=TAIL)
    bath_ = sc.bath(em_.phonon, T, dt_ps=0.2, memory_ps=12, width_ueV=w_, cutoff_meV=5.0)
    p_e = osm.shell_numbers(b_.U_inj_meV, b_.inj_gap_meV, T, 2)
    res = osm.run_source(bath_, pair_, rates_, clock, cavity, src.refill_ps, p_electrons=p_e, p_holes=[0.0] * 6 + [1.0])
    six = osm.contact_holes(pair_, contact, T, 2)[6]
    kept = math.exp(-hold / (math.exp(en_["B_e"] / (ts.KB_MEV_K * T)) / 1000.0 * 1000.0))
    return src, res.overlap, weighted_photons(bath_, pair_, rates_, clock, cavity, src, p_e) * six * kept


contact_runs = {}
for d, h, T, hold, six, factor in ((13.0, 5.0, 77.0, 60.0, 0.95, 1.1), (10.0, 7.0, 150.0, 80.0, 0.85, 1.0)):
    em_ = R.get("material", "ingaasp_inp").build({"diameter_nm": d, "height_nm": h}, T)
    s_ = contact_runs[T] = run(spec(T, mp={"diameter_nm": d, "height_nm": h},
                                    dp={"Q_closed": em_.E_X_meV * 1000.0, "hold_ps": hold,
                                        "injector_U_factor": factor}))
    o_ = s_["oneway"]
    src, m, n = direct_contact(d, h, T, hold, factor)
    src_p1, src_g2 = refilled(o_, src.p1, src.p2, src.g2)
    diff = max(abs(o_["p1"] - src_p1), abs(o_["g2"] - src_g2), abs(s_["n_ph"] - n), abs(s_["hom_I"] - m),
               max(abs(a - b) for a, b in zip(o_["holes_at_photon"], src.holes_at_photon[5:8])))
    check(f"14. contact, {d:g} x {h:g} nm, {T:g} K, injector U x {factor:g}: block equals the direct layer_source call "
          "(1e-9)", diff <= 1e-9,
          f"difference {diff:.2e}; p1 {o_['p1']:.4f}, g2 {o_['g2']:.5f}, overlap {s_['hom_I']:.4f}, photons "
          f"{s_['n_ph']:.4f}, valid {s_['valid']}")
    check(f"14. {T:g} K: photons are made with six holes above {six:g}", o_["holes_at_photon"][1] > six,
          f"5/6/7 holes: {', '.join(f'{v:.4f}' for v in o_['holes_at_photon'])}")
dflt = run(spec(77.0, mp={"diameter_nm": 13.0, "height_nm": 5.0}))
three = run(spec(77.0, mp={"diameter_nm": 13.0, "height_nm": 5.0}, dp={"steps": "3", "hold_ps": 45.0,
                                                                      "hole_contact_ns": 0.0}))
check("14. default drive, 13 x 5 nm, 77 K: valid, with the contact note",
      dflt["valid"] and "holes come and go, and the electron hops only while six are there" in " ".join(dflt["notes"])
      and "one step serves only" not in " ".join(dflt["notes"]), f"{dflt['invalid_reasons']}")
check("14. one step with the contact gives more photons than three steps of 45 ps without it",
      dflt["n_ph"] > three["n_ph"], f"{dflt['n_ph']:.4f} > {three['n_ph']:.4f}")
check("14. one step in fixed mode shows the hint",
      "one step serves only cycles that start with six holes" in
      " ".join(run(spec(dp={"refill_model": "fixed"}))["notes"]))
check("14. injector two with g2 above 0.02 points to injector one",
      two["g2_0"] > 0.02 and "drive.injector = one removes it" in " ".join(two["notes"]), f"g2 {two['g2_0']:.4f}")

# ------------------------------------------------------------------ 15. smaller injector dot
# references: the orchestrator's run with dot_pair patched in memory (opus-check/drive_injector.txt)
def injector_case(f):
    return run(spec(150.0, mp={"diameter_nm": 11.0, "height_nm": 6.0},
                    dp={"barrier_nm": 7.5, "hold_ps": 80.0, "injector_U_factor": f}))


inj = {f: injector_case(f) for f in (1.0, 1.1, 1.2)}
for f, ref in ((1.0, 0.0213), (1.1, 0.0151), (1.2, 0.0164)):
    s_ = inj[f]
    check(f"15. 11 x 6 nm, 150 K, injector U x {f:g}: g2 {ref} within 3 %", abs(s_["g2_0"] / ref - 1.0) <= 0.03,
          f"g2 {s_['g2_0']:.5f}, photons {s_['n_ph']:.4f}, overlap {s_['hom_I']:.4f}, valid {s_['valid']}")
spread = {k: max(s_[k] for s_ in inj.values()) - min(s_[k] for s_ in inj.values()) for k in ("n_ph", "hom_I")}
check("15. the factor leaves photons (0.002) and overlap (0.0005) unchanged",
      spread["n_ph"] <= 0.002 and spread["hom_I"] <= 0.0005,
      f"spread {spread['n_ph']:.5f} and {spread['hom_I']:.5f}")
ratio = inj[1.1]["g2_0"] / inj[1.0]["g2_0"]
check("15. g2(1.1) / g2(1.0) between 0.55 and 0.80 (independent chain: 0.62 to 0.64)", 0.55 <= ratio <= 0.80,
      f"{ratio:.3f}")
half = "or a smaller injector dot (drive.injector_U_factor about 1.1)"
text = {f: " ".join(s_["notes"]) for f, s_ in inj.items()}
check("15. the hint names a smaller injector dot at factor 1.0, not at 1.1",
      half in text[1.0] and "drive.injector = one removes it" in text[1.0] and half not in text[1.1],
      f"g2 {inj[1.0]['g2_0']:.4f} and {inj[1.1]['g2_0']:.4f}")

# ------------------------------------------------------------------ 16. what the page shows: caption and loss note
cap = dflt["captions"]["tau_ps"]
check("16. the one-way caption names the storage in the closed cavity, not the Purcell lifetime",
      "stored in the closed cavity" in cap and "does not use it" in cap and "Purcell" not in cap, cap)


def loss_note(**dp):
    s_ = run(spec(dp={"Q_closed": 5e4, **dp}))
    return " ".join(n for n in s_["notes"] if "lost inside the cavity" in n)


on_, off_ = loss_note(), loss_note(refill_model="fixed")
check("16. the loss note names its run, contact on: the six-hole run; n_ph averages over all hole states",
      "out, in the exact run that starts with six holes; n_ph averages over all hole states); raise drive.Q_closed" in on_,
      on_)
check("16. the loss note names its run, without the two-way contact: the exact run only",
      "out, in the exact run); raise drive.Q_closed" in off_, off_)

# ------------------------------------------------------------------ 7. JSON
s = runs[(77.0, 20.0, "quick")]
try:
    json.dumps(s)                                                     # no numpy types anywhere in the scalars
    back = json.loads(json.dumps(s["oneway"], allow_nan=False))       # and no NaN in the oneway block
    ok, det = back == s["oneway"], ""
except (TypeError, ValueError) as exc:
    ok, det = False, str(exc)[:200]
check("7. scalars round-trip through JSON (no numpy types; no NaN in the oneway block)", ok, det)

# ------------------------------------------------------------------ 16. refill of the injector from its reservoir
def well_case(T, d, h, **dp):
    return run(spec(T, mp={"diameter_nm": d, "height_nm": h}, dp=dp))


gated = {T: well_case(T, 11.0, 6.0) for T in (77.0, 300.0)}
chances = {T: s_["oneway"]["injector_refill"]["chance"] for T, s_ in gated.items()}
check("16. default is gated, with a refill chance below 1e-3 at 77 and 300 K",
      drv.param("reservoir").default == "gated" and max(chances.values()) < 1e-3
      and all(s_["oneway"]["injector_refill"]["mode"] == "gated" for s_ in gated.values()),
      ", ".join(f"{T:g} K {v:.2e}" for T, v in chances.items()))
full = well_case(77.0, 11.0, 6.0, reservoir="one_voltage")
base_, o_ = gated[77.0], full["oneway"]
ref_ = o_["injector_refill"]
check("16. one_voltage, 165 meV, 11 x 6 nm, 77 K: refill above 0.5, g2 far above the gated one, same n_ph and overlap",
      ref_["chance"] > 0.5 and full["g2_0"] > 10.0 * base_["g2_0"] and full["n_ph"] == base_["n_ph"]
      and full["hom_I"] == base_["hom_I"] and ref_["mode"] == "one_voltage" and ref_["fermi_meV"] > 0.0
      and abs(ref_["first_meV"] + 142.2) < 1e-9,
      f"chance {ref_['chance']:.3f}, g2 {full['g2_0']:.4f} against {base_['g2_0']:.4f}")
check("16. p0 + p1 + p2 = 1 and eta_prep = p1 + p2 with refill",
      abs(o_["p0"] + o_["p1"] + o_["p2"] - 1.0) < 1e-6 and abs(full["eta_prep"] - (o_["p1"] + o_["p2"])) < 1e-12)
check("16. the two-terminal note names the levels and the cures",
      "two terminals: the well stays full during the step and refills the injector through its p levels in"
      in " ".join(full["notes"]) and "a smaller drive.offset_meV lowers it" in " ".join(full["notes"])
      and "a third terminal must empty" not in " ".join(full["notes"]))
near = well_case(77.0, 10.0, 7.0, reservoir="one_voltage", offset_meV=100.0)
check("16. 10 x 7 nm, 77 K, offset 100 meV: refill chance below 0.02",
      near["oneway"]["injector_refill"]["chance"] < 0.02, f"{near['oneway']['injector_refill']['chance']:.4f}")
b_ = osm.dot_pair(dict(R.get("material", "ingaasp_inp").build({"diameter_nm": 11.0, "height_nm": 6.0}, 77.0)
                       .solved.energies), 6.0, barrier_nm=8.0, hole_gap_factor=0.5, injector_U_factor=1.1)
well_ = ir.Reservoir(ir.fermi_level_meV(1.2e12, 0.05, 77.0), fill_level_meV=3.0 + b_.U_inj_meV)
rates_ = ir.refill_rates(well_, ir.places(3.0 - 0.88 * 165.0, b_.U_inj_meV, b_.inj_gap_meV, 1), b_.inj_gap_meV, 77.0)
want = ir.refill_chance(rates_, 60.0)
check("16. the block's chance and rates equal the module's (1e-12)",
      abs(ref_["chance"] - want) <= 1e-12
      and max(abs(a - 1000.0 * b) for a, b in zip(ref_["rates_per_ns"], rates_)) <= 1e-9, f"{want:.6f}")
one_a = well_case(77.0, 11.0, 6.0, injector="one")
one_b = well_case(77.0, 11.0, 6.0, injector="one", reservoir="one_voltage")
check("16. injector one ignores one_voltage",
      one_b["oneway"]["injector_refill"]["mode"] == "gated" and numbers(one_a) == numbers(one_b)
      and one_a["oneway"]["injector_refill"] == one_b["oneway"]["injector_refill"])

print(f"{_N[1]}/{_N[0]} checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
