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
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import hole_layer as hl                         # noqa: E402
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
FIXED = {"refill_model": "fixed", "lo_phonons": "off", "barrier_nm": 7.0}     # the model before the hole layer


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
    return spec(T, mp={"diameter_nm": d, "height_nm": h}, dp={"Q_closed": em.E_X_meV * 1000.0, **dp})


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
    return res.overlap, res.photons, cnt.g2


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
    return res.overlap, src.stored * res.photons / res.stored_at_open * kept, cnt.g2, src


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
    m, n, g2 = direct(d, T, refill, exact=mix == "exact")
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
s = run(spec(300.0))
check("5. 300 K, 15 nm dot: flagged invalid because of the hole dwell time",
      not s["valid"] and any("sixth hole escapes" in r for r in s["invalid_reasons"]), "; ".join(s["invalid_reasons"])[:200])

# ------------------------------------------------------------------ 6. sweep
sw = engine.series(spec(), "drive.Q_closed", [5e4, 2e5, 8e5], ["n_ph", "hom_I"])
n = sw["y"]["n_ph"]
check("6. sweep over Q_closed runs and the photon number rises with it", not sw["failed"] and n[0] < n[1] < n[2],
      ", ".join(f"{v:.4f}" for v in n))

# ------------------------------------------------------------------ 8. hole layer against the independent prototype
# (T, layer, hold): stored photons (equal, intermediate, hard_wall), p1, g2, overlap and photons (intermediate)
PROTO = {(15.0, 5.0, 77.0, 1e12, 45.0): ((0.774, 0.820, 0.826), 0.990, 0.00137, 0.989, 0.812),
         (13.0, 5.0, 150.0, 1e12, 45.0): ((0.571, 0.654, 0.680), 0.956, 0.0177, 0.984, 0.643),
         (10.0, 7.0, 150.0, 2e12, 70.0): ((0.637, 0.647, 0.669), 0.915, 0.0039, 0.990, 0.648)}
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
HOT = dict(layer_density_cm2=2e12, barrier_nm=7.5, hold_ps=70.0)
one = run(layer_spec(13.0, 5.0, 230.0, injector="one", **HOT))
two = run(layer_spec(13.0, 5.0, 230.0, **HOT))
check("9. 13 x 5 nm, 230 K, one electron: overlap 0.96 to 0.985, photons 0.55 to 0.67, g2 below 0.005",
      0.96 <= one["hom_I"] <= 0.985 and 0.55 <= one["n_ph"] <= 0.67 and one["g2_0"] < 0.005,
      f"overlap {one['hom_I']:.4f}, photons {one['n_ph']:.4f}, g2 {one['g2_0']:.5f}, valid {one['valid']} "
      f"{'; '.join(one['invalid_reasons'])[:100]}")
check("9. with two electrons g2 is more than 10 times larger", two["g2_0"] > 10.0 * one["g2_0"],
      f"{two['g2_0']:.4f} against {one['g2_0']:.5f}")

# ------------------------------------------------------------------ 10. engine against the core, both injectors
for (d, h, T, dens, barrier, hold, inj), s in (((13.0, 5.0, 150.0, 1e12, 8.0, 45.0, "two"),
                                               layer_runs[(13.0, 5.0, 150.0, "intermediate")]),
                                              ((13.0, 5.0, 230.0, 2e12, 7.5, 70.0, "one"), one)):
    m, n, g2, src = direct_layer(d, h, T, dens, barrier, hold, inj)
    diff = max(abs(s["hom_I"] - m), abs(s["n_ph"] - n), abs(s["g2_0"] - g2))
    check(f"10. layer mode, injector {inj}: engine equals the direct core calls (1e-9)", diff <= 1e-9, f"{diff:.2e}")
    check(f"10. injector {inj}: count g2 equals layer_source g2 with the hole contact off (1e-9)",
          abs(s["g2_0"] - src.g2) <= 1e-9, f"{abs(s['g2_0'] - src.g2):.2e}")
em_ = emitter(15.0, 150.0)
fx = run(spec(150.0, dp={"refill_model": "fixed", "injector": "one", "refill_ps": 20.0}))
check("10. fixed mode, injector one: runs, emptying ratio and drain note reported",
      fx["oneway"]["emptying_ratio"] > 1.0 and "drain and its empty contact are not designed" in " ".join(fx["notes"]),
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
      and "g2 counts electrons" in n_layer and "drive.injector = one removes it" in n_layer
      and "LO phonons are switched off" in n_off and "LO phonons are switched off" not in n_layer)
o = one["oneway"]
try:
    ok = json.loads(json.dumps(o, allow_nan=False)) == o and bool(json.dumps(one))
except (TypeError, ValueError):
    ok = False
check("11. JSON round trip in layer mode; the block carries the layer, LO modes, injector and electron dwell",
      ok and o["injector"] == "one" and o["lo_phonons"] and o["layer_felt_cm2"] > 0 and o["electron_dwell_ns"] > 0
      and o["refill_model"] == "layer" and o["photons_one_state"] > 0)
for path, values in (("drive.layer_density_cm2", [5e11, 1e12, 2e12]), ("T_K", [77.0, 110.0, 150.0])):
    sw = engine.series(spec(), path, values, ["n_ph", "g2_0"])
    check(f"11. sweep over {path} runs", not sw["failed"] and all(math.isfinite(v) for v in sw["y"]["n_ph"]),
          ", ".join(f"{v:.4f}" for v in sw["y"]["n_ph"]))

# ------------------------------------------------------------------ 7. JSON
s = runs[(77.0, 20.0, "quick")]
try:
    json.dumps(s)                                                     # no numpy types anywhere in the scalars
    back = json.loads(json.dumps(s["oneway"], allow_nan=False))       # and no NaN in the oneway block
    ok, det = back == s["oneway"], ""
except (TypeError, ValueError) as exc:
    ok, det = False, str(exc)[:200]
check("7. scalars round-trip through JSON (no numpy types; no NaN in the oneway block)", ok, det)

print(f"{_N[1]}/{_N[0]} checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
