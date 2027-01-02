"""Checks of fsim_core/onehole_source.py (optical dot that keeps its electrons and receives one hole per cycle).

The reference numbers in verify/data/onehole_refs.json were written before the module (main session and two separate
models). Check 10 compares overlap() with a full density matrix built here. Exit 0 iff every check passes.

Run:  python verify/verify_onehole_source.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from itertools import product
from math import comb
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402
from scipy.linalg import expm                                  # noqa: E402

from fsim_core import gate_clock as gc                         # noqa: E402
from fsim_core import onehole_source as oh                     # noqa: E402
from fsim_core.disk_levels import ShellFactors                 # noqa: E402
from fsim_core.compose import registry                         # noqa: E402

_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


REFS = json.loads((ROOT / "verify" / "data" / "onehole_refs.json").read_text(encoding="utf-8"))
CAV = REFS["cavity"]


def dot_of(d, stored):
    return oh.StoredDot(stored, d["D_e"], d["D_e2"], d["D_h"], d["D_h2"], d["U_ee"], d["U_eh"], d["U_hh"])


def storage_of(line_coupling, linewidth, lifetime_ns=CAV["lifetime_ns"], auger_ps=0.0):
    return oh.Storage(math.sqrt(2.0) * line_coupling, linewidth, CAV["kappa_out_ueV"], CAV["kappa_int_ueV"],
                      CAV["leak_ueV"], CAV["open_rise_ps"], lifetime_ns, auger_ps)


def step_of(width, holes, attraction, **kw):
    return oh.HoleStep(width_meV=width, holes=holes, attraction_meV=tuple(attraction), hold_ps=CAV["hold_ps"],
                       removal_ps=CAV["removal_ps"], **kw)


def photon_case(r):
    o = r["options"]
    contact = oh.ElectronContact(r["fermi_offset_meV"], *o.get("tc", (5.0, 5.0, 5.0)), relax_ps=o.get("tps", 4.0))
    return (dot_of(r["dot"], r["dot"]["stored"]), contact,
            step_of(r["hop_width_meV"], o.get("holes", 2), REFS["attraction_meV"]),
            storage_of(r["dot"]["line_coupling_ueV"], r["linewidth_ueV"], auger_ps=1000.0 * o.get("auger_ns", 0.0)))


# ------------------------------------------------------------------ 1. photon rows
for r in REFS["photon"]:
    tag = f"{r['name']}, {r['T_K']:g} K"
    case = photon_case(r)
    x = oh.run(*case, r["T_K"], r["step_ps"])
    worst = max(abs(getattr(x, k) - r[k]) for k in ("photons", "stored", "hole_left", "in_injector", "p_target"))
    ints = max(abs(x.photon_ps / r["int_photon_ps"] - 1.0), abs(x.hole_ps / r["int_hole_ps"] - 1.0))
    rem = abs(x.left_after_removal - r["left_after_removal"])
    check(f"1. {tag}: photons, stored, hole, injector, p_target 0.002; integrals 0.5 %; window; removal",
          worst <= 0.002 and ints <= 0.005 and abs(x.window_meV - r["window_meV"]) <= 0.01
          and (rem <= 0.03 * r["left_after_removal"] or rem <= 1e-7), f"worst {worst:.1e}, integrals {ints:.1e}")
    ov, light = oh.overlap(*case, r["T_K"], r["step_ps"])
    check(f"1. {tag}: overlap 0.001 and light 0.003",
          abs(ov - r["overlap"]) <= 0.001 and abs(light - r["all_light"]) <= 0.003,
          f"overlap {ov:.5f} vs {r['overlap']:.5f}, light {light:.5f} vs {r['all_light']:.5f}")
    y = oh.run(*case, r["T_K"])
    check(f"1. {tag}: the step found by step_ps = None is at least as good", y.photons >= r["photons"] - 1e-6,
          f"step {y.step_ps:g} ps, {y.photons:.5f} vs {r['photons']:.5f}")

# ------------------------------------------------------------------ 2. attraction
worst = 0.0
for r in REFS["attraction"]:
    dot = oh.StoredDot(6, 1.0, 1.0, 1.0, 1.0, r["U_ee"], 1.0, r["U_hh"], r["d_places"])
    got = oh.attraction(dot, r["distance_nm"], r["U_hh_injector"])
    worst = max(worst, *(abs(a - b) for a, b in zip(got, r["attraction_meV"])),
                abs(oh.pair_energy(r["U_hh_injector"], r["U_hh"], r["distance_nm"]) - r["V_hh_meV"]))
check(f"2. attraction and V_hh of {len(REFS['attraction'])} reference rows (0.02 meV)", worst <= 0.02, f"{worst:.1e}")

# ------------------------------------------------------------------ 3. hop line of the hole
hl = REFS["hop_line"]
for r in hl["rows"]:
    line = oh.hole_line(r["T_K"], hl["linewidth_ueV"][str(int(r["T_K"]))], hl["extra_width_meV"], hl["distance_nm"],
                        hl["length_nm"])
    R0 = line.rate(0.0)
    ok, worst = abs(R0 / r["R0"] - 1.0) <= 0.01, 0.0
    for x, want in r["ratio"].items():
        got = line.rate(-float(x)) / R0
        if want > 2e-5:
            worst = max(worst, abs(got / want - 1.0))
            ok = ok and abs(got / want - 1.0) <= 0.03
        else:
            ok = ok and got <= 5e-5
    check(f"3. hop line at {r['T_K']:g} K: R(0) 1 %, ratios 3 %", ok, f"R0 {R0:.4f} vs {r['R0']:.4f}, {worst:.1e}")

# ------------------------------------------------------------------ 4. loading
bad, worst_c, worst_t = [], 0.0, 0.0
for r in REFS["loading"]:
    x = oh.loading(r["levels_meV"], r["U_meV"], r["T_K"], r["holes"], r["surplus"], r["escape_ps"])
    dc, de = abs(x.chance - r["chance"]), abs(x.edge_meV - r["edge_meV"])
    dt = abs(x.time_ps / r["time_ps"] - 1.0) if de == 0 else 0.0
    worst_c, worst_t = max(worst_c, dc), max(worst_t, dt)
    if not (dc <= 0.005 and (de <= 2.0 or dc <= 0.001) and dt <= 0.03):
        bad.append((r["T_K"], r["holes"], r["U_meV"], x, r["chance"], r["edge_meV"], r["time_ps"]))
check(f"4. {len(REFS['loading'])} loading rows: chance 0.005, edge 2 meV, time 3 %", not bad,
      f"worst chance {worst_c:.1e}, time {worst_t:.1e}; {bad[:2]}")

# ------------------------------------------------------------------ 5. full density-matrix code, two electrons
for r in REFS["lindblad_two_electrons"]:
    x = oh.run(dot_of(r, 2),
               oh.ElectronContact(r["fermi_offset_meV"], *r["contact_ps"], relax_ps=r["relax_ps"]),
               step_of(r["hop_width_meV"], 1, r["attraction_meV"], hop_ps=5.0),
               storage_of(r["line_coupling_ueV"], r["linewidth_ueV"], r["lifetime_ns"]), r["T_K"], r["step_ps"])
    check(f"5. density-matrix code {r['name']}: photons 0.015, hole_left 0.012",
          abs(x.photons - r["photons"]) <= 0.015 and abs(x.hole_left - r["hole_left"]) <= 0.012,
          f"photons {x.photons:.4f} vs {r['photons']}, hole {x.hole_left:.4f} vs {r['hole_left']}, "
          f"p_target {x.p_target:.3f}")

# ------------------------------------------------------------------ 6. another author's six-electron model
for r in REFS["separate_six_electrons"]:
    for holes, key in ((1, "photons_one"), (2, "photons_two")):
        x = oh.best(dot_of(r, 6), oh.ElectronContact(0.0, *r["contact_ps"]),
                    step_of(r["hop_width_meV"], holes, r["attraction_meV"]),
                    storage_of(r["line_coupling_ueV"], 62.914165271989425), r["T_K"])
        check(f"6. separate model {r['name']}, {holes} hole(s): best within 0.025",
              abs(x.photons - r[key]) <= 0.025, f"{x.photons:.4f} vs {r[key]}")

# ------------------------------------------------------------------ 7. phonon factor
for r in REFS["phonon_factor"]:
    ph = registry.get("material", "ingaasp_inp").build(
        {"diameter_nm": r["diameter_nm"], "height_nm": r["height_nm"]}, r["T_K"]).phonon
    z = oh.phonon_factor(ph, r["T_K"], r["linewidth_ueV"], r["g_ueV"])
    check(f"7. phonon factor at {r['T_K']:g} K within 0.02", abs(z - r["factor"]) <= 0.02, f"{z:.4f} vs {r['factor']}")
check("7. no phonons gives 1", oh.phonon_factor(None, 77.0, 63.0, 243.0) == 1.0)

# ------------------------------------------------------------------ 8. limits
row6, row2 = REFS["photon"][3], REFS["photon"][15]
dot, contact, step, storage = photon_case(row6)
T, n = row6["T_K"], row6["step_ps"]
ov0, _ = oh.overlap(dot, contact, step, replace(storage, leak_ueV=0.0), T, n)
check("8. no leak: overlap 1 within 1e-3", abs(ov0 - 1.0) <= 1e-3, f"{ov0:.6f}")
ovs = [oh.overlap(dot, contact, step, replace(storage, leak_ueV=v), T, n)[0] for v in (0.2, 1.0, 5.0)]
check("8. the overlap falls when the leak grows", ov0 > ovs[0] > ovs[1] > ovs[2], ", ".join(f"{v:.5f}" for v in ovs))
x = oh.run(dot, contact, step, replace(storage, leak_ueV=0.0, kappa_int_ueV=0.0, lifetime_ns=1e15), T, n)
total = x.stored + x.hole_left + x.in_injector
check("8. no loss: stored + hole_left + in_injector = 1 within 1e-6", abs(total - 1.0) <= 1e-6, f"{total:.10f}")

for row in (row6, row2):
    d, c, s, st = photon_case(row)
    model = oh._Model(d, c, s, st, row["T_K"])
    p = expm(model.matrix(st.leak_ueV, False)[0] * 1e4) @ np.eye(model.n)[model.index[model.c0]]
    kT = oh.KB * row["T_K"]
    last = (2, 3, 0) if d.stored == 6 else (1, 0, 0)
    ef = oh._energy(d, s, model.c0, oh._G) - oh._energy(d, s, last, oh._G) + c.fermi_offset_meV
    E = np.array([oh._energy(d, s, cf, oh._A) - ef * sum(cf) for cf in model.configs])
    g = np.array([comb(2, a) * comb(4, b) * comb(d.d_places, e) for a, b, e in model.configs])
    want = g * np.exp(-(E - E.min()) / kT)
    want /= want.sum()
    worst = float(np.abs(p[:model.nc] - want).max())
    check(f"8. {d.stored} electrons, no hop: grand canonical distribution within 1e-6", worst <= 1e-6, f"{worst:.1e}")

base = oh.run(dot, contact, step, storage, T, n).photons
for name, st, hs in (("kappa_int", replace(storage, kappa_int_ueV=5.0), step),
                     ("Auger", replace(storage, auger_ps=200.0), step),
                     ("a slower hop", storage, replace(step, hop_ps=15.0))):
    v = oh.run(dot, contact, hs, st, T, n).photons
    check(f"8. photons fall with {name}", v < base, f"{v:.5f} < {base:.5f}")
p1, p2, g2 = oh.count(0.8, 0.0)
check("8. count without a second hole gives g2 = 0", p1 == 0.8 and p2 == 0.0 and g2 == 0.0)
p1, p2, g2 = oh.count(0.8, 2.0)
check("8. count clips p_second to 1", p1 == 0.0 and p2 == 0.8 and abs(g2 - 1.6 / 1.6**2) < 1e-12)
line = oh.hole_line(77.0, 63.0)
sh = oh.second_hole(line, 0.0, 0.0, 5.0, 2.0, 3.0)
check("8. second_hole without a lock is (photon_ps + hole_ps) / hop_ps", abs(sh - 1.0) <= 1e-12, f"{sh:.6f}")

# ------------------------------------------------------------------ 9. input checks
good_dot = dict(stored=6, D_e_meV=40.0, D_e2_meV=50.0, D_h_meV=30.0, D_h2_meV=40.0, U_ee_meV=15.0, U_eh_meV=16.0,
                U_hh_meV=17.0, d_places=4)
bad_inputs = [(oh.StoredDot, good_dot, k, 3 if k in ("stored", "d_places") else 0.0) for k in good_dot]
good_contact = dict(fermi_offset_meV=19.0, s_ps=5.0, p_ps=5.0, d_ps=5.0, relax_ps=4.0, relax_d_ps=2.0,
                    hole_relax_ps=1.0)
bad_inputs += [(oh.ElectronContact, good_contact, k, float("nan") if k == "fermi_offset_meV" else 0.0)
               for k in good_contact]
bad_inputs += [(oh.HoleStep, {}, k, v) for k, v in (("hop_ps", 0.0), ("width_meV", -1.0), ("holes", 3),
                                                    ("attraction_meV", (1.0, 2.0)), ("hold_ps", -101.0),
                                                    ("removal_ps", float("inf")))]
good_store = dict(g_ueV=200.0, linewidth_ueV=60.0, kappa_out_ueV=83.0)
bad_inputs += [(oh.Storage, good_store, k, v) for k, v in (
    ("g_ueV", 0.0), ("linewidth_ueV", -1.0), ("kappa_out_ueV", 0.0), ("kappa_int_ueV", -1.0), ("leak_ueV", -0.1),
    ("open_rise_ps", -1.0), ("lifetime_ns", 0.0), ("auger_ps", -1.0), ("phonon_factor", float("nan")),
    ("detuning_meV", float("nan")), ("detuning_meV", float("inf")))]
case = dict(dot=dot, contact=contact, step=step, storage=storage, T_K=T, step_ps=n)
bad_inputs += [(oh.run, case, k, v) for k, v in (("dot", None), ("contact", None), ("step", None), ("storage", None),
                                                 ("T_K", 0.0), ("step_ps", 0.0), ("max_ps", -1))]
bad_inputs += [(oh.overlap, case, k, v) for k, v in (("dt_ps", 0.0), ("shift_meV", float("nan")), ("tail_ps", -1.0))]
pairs = dict(U1=20.0, U2=20.0, d=6.0)
bad_inputs += [(oh.pair_energy, pairs, k, -1.0) for k in pairs]
att = dict(dot=dot, distance=6.0, U_hh_injector=20.0)
bad_inputs += [(oh.attraction, att, k, v) for k, v in (("dot", 1), ("distance", -1.0), ("U_hh_injector", 0.0))]
hline = dict(T=77.0, linewidth_ueV=60.0, extra_width_meV=0.1, distance_nm=6.5, length_nm=5.0)
bad_inputs += [(oh.hole_line, hline, k, -1.0) for k in hline]
second = dict(line=line, L1=1.0, L2=1.0, hop_ps=5.0, photon_ps=1.0, hole_ps=1.0)
bad_inputs += [(oh.second_hole, second, k, v) for k, v in (
    ("line", 0), ("L1", float("nan")), ("L2", float("inf")), ("hop_ps", 0.0), ("photon_ps", -1.0), ("hole_ps", -1.0))]
bad_inputs += [(oh.count, dict(arrived=0.5, p_second=0.1), k, -1.0) for k in ("arrived", "p_second")]
ld = dict(levels_meV=(0.0, 30.0, 54.0, 78.0), U_meV=27.0, T_K=77.0, holes=2, surplus=0.01, escape_ps=40.0)
bad_inputs += [(oh.loading, ld, k, v) for k, v in (
    ("levels_meV", (0.0, 1.0)), ("U_meV", -1.0), ("T_K", 0.0), ("holes", 3), ("surplus", 1.0), ("escape_ps", 0.0))]
phf = dict(ph=None, T_K=77.0, linewidth_ueV=60.0, g_ueV=200.0, cutoff_meV=5.0, refill_ps=4.0, lifetime_ns=1.2)
bad_inputs += [(oh.phonon_factor, phf, k, -1.0) for k in phf if k != "ph"]
for fn, good, name, value in bad_inputs:
    try:
        fn(**{**good, name: value})
        ok, det = False, "no error"
    except ValueError as exc:
        ok, det = str(exc).startswith(name + " ") and "got" in str(exc), str(exc)
    check(f"9. ValueError of {fn.__name__} names {name}", ok, det)


# ------------------------------------------------------------------ 10. overlap against a full density matrix
def full_liouvillian(model, storage, kappa, during, shift_meV):
    """(Liouvillian, a) of all states: the classical states, one photon-gone copy v(c) of each "g" state and a sink;
    a = sum_c |v(c)><g(c)|. The line rates and the detuning are written out here, not taken from model.matrix."""
    nc, m = model.nc, 4 * model.nc
    dim = m + nc + 1
    ket = lambda to, frm: np.outer(np.eye(dim)[to], np.eye(dim)[frm])
    v = lambda i: i - 3 * nc + m                          # copy of the "g" state i
    a = sum(ket(m + i, 3 * nc + i) for i in range(nc))
    one = np.eye(dim)
    W = model.W + (model.H if during else 0.0)
    kap = (kappa + storage.kappa_int_ueV) * 1e-3 / oh.HBAR
    jumps = []
    for i, j in product(range(m), range(m)):
        if W[j, i] > 0:                                   # an electron jump does not look at the photon
            op = ket(j, i) + (ket(v(j), v(i)) if i >= 3 * nc else 0.0)
            jumps.append(math.sqrt(W[j, i]) * op)
    jumps += [math.sqrt(model.decay[i]) * ket(dim - 1, i) for i in range(m) if model.decay[i] > 0]
    jumps.append(math.sqrt(kap) * a)
    jumps.append(math.sqrt(storage.linewidth_ueV * 1e-3 / oh.HBAR) * sum(ket(nc + i, nc + i) for i in range(nc)))
    if during:
        exits = W.sum(axis=0) + model.decay
        for s, g, delta, prob, (up, down) in model.lines:
            gam = 0.5e-3 * storage.linewidth_ueV + 0.5 * oh.HBAR * (exits[s] + exits[g] + kap)
            x = delta + storage.detuning_meV
            rate = float(prob @ (2.0 * model.G**2 * gam / ((x**2 + gam**2) * oh.HBAR)))
            jumps += [math.sqrt(rate * up) * ket(g, s), math.sqrt(rate * down) * ket(s, g)]
    H = model.G / oh.HBAR * (ket(model.s0, model.g0) + ket(model.g0, model.s0))
    H = H + (storage.detuning_meV + (0.0 if during else shift_meV)) / oh.HBAR * ket(model.s0, model.s0)
    L = -1j * (np.kron(H, one) - np.kron(one, H.T))
    for c in jumps:
        cc = c.T @ c
        L += np.kron(c, c) - 0.5 * (np.kron(cc, one) + np.kron(one, cc.T))
    return L, a


def full_overlap(dot, contact, step, storage, T_K, step_ps, tail_ps, shift_meV=20.0):
    """overlap() with dt 1 ps and no opening ramp, from the density matrix of full_liouvillian;
    G1 = tr(a^+ e^{Lt}(a rho))."""
    model = oh._Model(dot, contact, step, storage, T_K)
    nc, m = model.nc, 4 * model.nc
    dim = m + nc + 1
    N = int(round(step_ps + step.hold_ps + tail_ps))
    cache = {}
    rho = np.zeros(dim * dim, complex)
    start = model.start()[:m]
    rho[np.arange(m) * (dim + 1)] = start
    a = full_liouvillian(model, storage, 0.0, False, shift_meV)[1]
    one = np.eye(dim)
    lower = np.kron(a, one)                               # rho -> a rho
    trace = a.reshape(-1)                                 # X -> tr(a^+ X)
    number = (a.T @ a).reshape(-1)
    X, w, P, pairs, prev = np.zeros((dim * dim, N), complex), np.zeros(N), np.zeros(N), 0.0, None
    for j in range(N):
        t = j + 0.5
        during = t < step_ps
        kappa = storage.kappa_out_ueV if t > step_ps + step.hold_ps else storage.leak_ueV
        if (kappa, during) not in cache:
            cache[kappa, during] = expm(full_liouvillian(model, storage, kappa, during, shift_meV)[0] * 0.5)
        U = cache[kappa, during]
        w[j] = kappa * 1e-3 / oh.HBAR
        rho = U @ (rho if j == 0 else prev @ rho)
        if j:
            X[:, :j] = U @ (prev @ X[:, :j])
            pairs += w[j] * float(w[:j] @ np.abs(trace @ X[:, :j]) ** 2)
        P[j] = float((number @ rho).real)
        X[:, j] = lower @ rho
        prev = U
    light = float(w @ P)
    return float((2.0 * pairs + np.sum((w * P) ** 2)) / light**2), light


d2, c2, s2, st2 = photon_case(REFS["photon"][16])
s2, st2 = replace(s2, hold_ps=5.0), replace(st2, open_rise_ps=0.0)
want = full_overlap(d2, c2, s2, st2, 150.0, 30.0, 40.0)
got = oh.overlap(d2, c2, s2, st2, 150.0, 30.0, tail_ps=40.0)
check("10. overlap and light equal those of the full density matrix (two electrons, 150 K) within 1e-8",
      max(abs(got[0] - want[0]), abs(got[1] - want[1])) <= 1e-8,
      f"overlap {got[0]:.8f} vs {want[0]:.8f}, light {got[1]:.8f} vs {want[1]:.8f}")

# ------------------------------------------------------------------ 11. the opening starts inside the step
d, c, s, st = photon_case(row6)
a, b = oh.run(d, c, replace(s, hold_ps=0.0), st, T, n), oh.run(d, c, replace(s, hold_ps=-1e-9), st, T, n)
check("11. hold 0 and hold -1e-9 give the same photons within 1e-6", abs(a.photons - b.photons) <= 1e-6,
      f"{a.photons:.9f} vs {b.photons:.9f}")

dark = replace(st, leak_ueV=0.0)
for hold, rise in product((-5.0, -10.0, -20.0), (20.0, 50.0)):
    hs, ss = replace(s, hold_ps=hold), replace(dark, open_rise_ps=rise)
    x = oh.run(d, c, hs, ss, T, n)
    light = oh.overlap(d, c, hs, ss, T, n, dt_ps=0.25)[1]
    check(f"11. hold {hold:g}, rise {rise:g}: photons of run equal the light of overlap within 2e-3",
          abs(x.photons - light) <= 2e-3, f"{x.photons:.5f} vs {light:.5f}")

# nothing is lost without leak, internal loss and lifetime: what is not counted has not yet left after the window
hs = replace(s, hold_ps=-10.0)
ss = replace(dark, kappa_int_ueV=0.0, lifetime_ns=1e15, open_rise_ps=20.0)
x = oh.run(d, c, hs, ss, T, n)
uncounted = x.stored * (1.0 - oh._collected(ss, hs.hold_ps))
total = x.photons + uncounted + x.hole_left + x.in_injector
check("11. hold -10, no loss: photons + not yet out + hole_left + in_injector = 1 within 1e-6",
      abs(total - 1.0) <= 1e-6, f"{total:.10f}")

keys = ("photons", "stored", "hole_left", "in_injector", "left_after_removal", "photon_ps", "hole_ps")
for hold, rise, step_ps in ((-10.0, 20.0, 60.0), (-7.3, 0.0, 40.7), (-23.5, 12.5, 55.2)):
    hs, ss = replace(s, hold_ps=hold), replace(st, open_rise_ps=rise)
    x = oh.run(d, c, hs, ss, T, step_ps)
    sub, oh._SUB_PS = oh._SUB_PS, 0.5 * oh._SUB_PS
    y = oh.run(d, c, hs, ss, T, step_ps)
    oh._SUB_PS = sub
    worst = max(abs(getattr(x, k) - getattr(y, k)) / max(abs(getattr(y, k)), 1.0) for k in keys)
    check(f"11. hold {hold:g}, rise {rise:g}, step {step_ps:g}: half the sub-step changes less than 5e-4",
          worst <= 5e-4 and x.step_ps == step_ps, f"{worst:.1e}")

hs = replace(s, hold_ps=-10.0)
x = oh.run(d, c, hs, st, T)
brute = max((oh.run(d, c, hs, st, T, float(m)) for m in range(20, 121)), key=lambda r: r.photons)
check("11. hold -10: step_ps = None is the best of the steps 20 to 120",
      x.step_ps == brute.step_ps and abs(x.photons - brute.photons) <= 1e-10,
      f"step {x.step_ps:g} vs {brute.step_ps:g}, {x.photons:.8f} vs {brute.photons:.8f}")
x = oh.best(d, c, hs, st, T)
brute = max((oh.run(d, replace(c, fermi_offset_meV=float(0.05 * k * x.window_meV)), hs, st, T)
             for k in range(3, 19)), key=lambda r: r.photons)
check("11. hold -10: best equals the best of its sixteen runs",
      x.fermi_offset_meV == brute.fermi_offset_meV and x.photons == brute.photons,
      f"{x.photons:.8f} vs {brute.photons:.8f}")

for fn in (oh.run, oh.overlap):
    try:
        fn(d, c, replace(s, hold_ps=-10.0), st, T, 5.0)
        ok, det = False, "no error"
    except ValueError as exc:
        ok, det = str(exc).startswith("step_ps ") and "got" in str(exc), str(exc)
    check(f"11. ValueError of {fn.__name__} with step 5 and hold -10", ok, det)

# ------------------------------------------------------------------ 12. detuning of the dot from the cavity
d, c, s, st = photon_case(row6)
a, b = oh.run(d, c, s, st, T), oh.run(d, c, s, replace(st, detuning_meV=0.0), T)
oa, ob = oh.overlap(d, c, s, st, T, n), oh.overlap(d, c, s, replace(st, detuning_meV=0.0), T, n)
check("12. detuning 0 given explicitly: photons, step and overlap bit-identical to the default",
      a.photons == b.photons and a.step_ps == b.step_ps and oa == ob, f"{a.photons!r}, step {a.step_ps:g}, {oa[0]!r}")

# +0.7 meV against the density matrix: hole in the injector, 400 ps without light, then the step; the photon in the
# cavity leaves through the output (no ramp, no leak) after a pause of 5 ps
d2, c2, s2, st2 = photon_case(REFS["photon"][16])
s2 = replace(s2, hold_ps=5.0)
st2 = replace(st2, open_rise_ps=0.0, leak_ueV=0.0, detuning_meV=0.7)
model = oh._Model(d2, c2, s2, st2, 150.0)
m = 4 * model.nc
dim = m + model.nc + 1
p0 = np.zeros(m)
p0[model.index[model.c0]] = 1.0
p0 = expm((model.W - np.diag(model.W.sum(axis=0) + model.decay)) * 400.0) @ p0
rho = np.zeros(dim * dim, complex)
rho[np.arange(m) * (dim + 1)] = p0
L, lower = full_liouvillian(model, st2, 0.0, True, 0.0)
rho = expm(L * 30.0) @ rho
stored = float(((lower.T @ lower).reshape(-1) @ rho).real)
k1, ki = st2.kappa_out_ueV * 1e-3 / oh.HBAR, st2.kappa_int_ueV * 1e-3 / oh.HBAR
want = stored * math.exp(-ki * 5.0) * k1 / (k1 + ki) * -math.expm1(-(k1 + ki) * 200.0)
x = oh.run(d2, c2, s2, st2, 150.0, 30.0)
x0 = oh.run(d2, c2, s2, replace(st2, detuning_meV=0.0), 150.0, 30.0)
check("12. +0.7 meV: photons equal those of the density matrix within 1e-3, well below detuning 0",
      abs(x.photons - want) <= 1e-3 and x.photons < x0.photons - 0.01,
      f"{x.photons:.6f} vs {want:.6f}; detuning 0: {x0.photons:.6f}")
ov_st = replace(st2, leak_ueV=CAV["leak_ueV"])
want = full_overlap(d2, c2, s2, ov_st, 150.0, 30.0, 40.0)
got = oh.overlap(d2, c2, s2, ov_st, 150.0, 30.0, tail_ps=40.0)
check("12. +0.7 meV: overlap and light equal those of the density matrix within 1e-8",
      max(abs(got[0] - want[0]), abs(got[1] - want[1])) <= 1e-8,
      f"overlap {got[0]:.8f} vs {want[0]:.8f}, light {got[1]:.8f} vs {want[1]:.8f}")

for sign in (1.0, -1.0):
    ph, ovs = [], []
    for v in (0.0, 0.25, 0.5, 1.0):
        ss = replace(st, detuning_meV=sign * v)
        x = oh.run(d, c, s, ss, T)
        ph.append(x.photons)
        ovs.append(oh.overlap(d, c, s, ss, T, x.step_ps)[0])
    check(f"12. detuning {sign:+g} x (0, 0.25, 0.5, 1) meV: photons fall, overlap between 0.9 and 1",
          ph[0] > ph[1] > ph[2] > ph[3] and all(0.9 <= o <= 1.0 for o in ovs),
          "photons " + ", ".join(f"{v:.4f}" for v in ph) + "; overlap " + ", ".join(f"{v:.4f}" for v in ovs))

hs = replace(s, hold_ps=-10.0)
ss = replace(st, leak_ueV=0.0, open_rise_ps=20.0, detuning_meV=0.5)
x = oh.run(d, c, hs, ss, T, n)
light = oh.overlap(d, c, hs, ss, T, n, dt_ps=0.25)[1]
check("12. hold -10, rise 20, 0.5 meV: photons of run equal the light of overlap within 2e-3",
      abs(x.photons - light) <= 2e-3, f"{x.photons:.5f} vs {light:.5f}")

# ------------------------------------------------------------------ 13. the release with the real gate
# 13a. One line and one electron configuration, built from the release's own inner step and two-time function, against
# the exact phonon calculation oneway_cavity.run (one line, refill 4 ps). The line is moved after the step. The exact
# overlaps are those of the late-light calculation of 26 Dec 2026 (part 1), written in here: that run takes long.
from fsim_core.compose import ensure_loaded                    # noqa: E402

ensure_loaded()


def reduced(T, shift_meV, dt=0.2):
    """Overlap for one line. States: before the loading, carrier in the dot, photon (no carrier), photon (refilled)."""
    em = registry.get("material", "inas_inalas_inp").build({"diameter_nm": 25.0}, T)
    loss = 1000.0 * em.E_X_meV / 180000.0                                # ueV, closed cavity of the card
    g_ueV, kappa_out, leak = 96.6, 32.0 - loss, 0.1
    width = 1000.0 * oh.HBAR * 1e-3 * em.gamma_star_ns                   # ueV
    eps, A, B2 = oh.phonon_wings(em.phonon, T)
    G2 = (g_ueV * 1e-3) ** 2 / 2.0

    def side(d):
        return 2.0 * math.pi * G2 * np.interp(-np.asarray(d, float), eps, A) / oh.HBAR

    W = np.zeros((4, 4))
    W[1, 0] = 1.0 / 33.0                                                 # loading in the hop time
    W[3, 2] = 1.0 / 4.0                                                  # refill after the photon
    decay = np.array([0.0, (em.gamma0_ns + em.k_nr_ns) * 1e-3, 0.0, 0.0])
    step_ps, ramp, opening, rise, tail = 116.0, 11.0, 104.0, 50.0, 200.0
    N = int(round((max(step_ps + ramp, opening + rise) + tail) / dt))
    t = (np.arange(N) + 0.5) * dt
    D = shift_meV * np.clip((t - step_ps) / ramp, 0.0, 1.0)
    kappa = leak + (kappa_out - leak) * np.clip((t - opening) / rise, 0.0, 1.0)
    cache = {}

    def half(j):
        key = (round(float(D[j]), 5), round(float(kappa[j]), 5))
        if key not in cache:
            L, O = oh._step_matrices(W, decay, np.array([2, 3]), 1, 2, [], G2 * B2, side, width, loss, float(kappa[j]),
                                     float(D[j]))
            cache[key] = expm(L * dt / 2.0), expm(O * dt / 2.0)
        return cache[key]

    p0 = np.zeros(6)
    p0[0] = 1.0
    return oh._two_time(half, p0, kappa * 1e-3 * dt / oh.HBAR, np.array([2, 3]))[0]


for T, shift, exact in ((77.0, 1.0, 0.9224), (77.0, 2.0, 0.9685), (100.0, 1.0, 0.8915), (100.0, 2.0, 0.9525)):
    got = reduced(T, shift)
    check(f"13. one line {shift:g} meV from the cavity at {T:g} K: overlap equals the exact phonon run {exact} within 0.01",
          abs(got - exact) <= 0.01, f"{got:.4f}")

# 13b. the limit of overlap(): line 20 meV away, no side band, ideal step, output left open
d, c, s, st = photon_case(row6)
model = oh._Model(d, c, s, st, T)
nc = model.nc
photon = np.arange(3 * nc, 4 * nc)
opening = n + s.hold_ps
N = int(round(opening + st.open_rise_ps + 200.0))
t = np.arange(N) + 0.5
kappa = st.leak_ueV + (st.kappa_out_ueV - st.leak_ueV) * (np.clip((t - opening) / st.open_rise_ps, 0.0, 1.0)
                                                          if st.open_rise_ps > 0 else (t > opening))
cache = {}


def half(j):
    during = bool(t[j] < n)
    key = (float(kappa[j]), during)
    if key not in cache:
        L, O = oh._step_matrices(model.W + model.H if during else model.W, model.decay, photon, model.s0, model.g0,
                                 model.lines if during else [], model.G**2, None, st.linewidth_ueV, st.kappa_int_ueV,
                                 float(kappa[j]), st.detuning_meV + (0.0 if during else 20.0))
        cache[key] = expm(L / 2.0), expm(O / 2.0)
    return cache[key]


new = oh._two_time(half, model.start(), kappa * 1e-3 / oh.HBAR, photon)[:2]
old = oh.overlap(d, c, s, st, T, n)
check("13. line 20 meV away, no side band, ideal step, output open: the inner step equals overlap() within 1e-6",
      max(abs(a - b) for a, b in zip(new, old)) <= 1e-6, f"overlap {new[0]:.8f} vs {old[0]:.8f}")

# 13c. time step, on the card with the narrower injector
import yaml                                                    # noqa: E402

from fsim_core.compose import engine                            # noqa: E402


def plain(v):
    """A card's spec without the provenance wrappers."""
    if isinstance(v, dict):
        return v["value"] if "value" in v and "tag" in v else {k: plain(x) for k, x in v.items()}
    return v


# the settings of that card on 27 December 2026: the numbers of 13e were calculated for them
card = json.loads((ROOT / "verify" / "data" / "cards_before_27dec.json")
                  .read_text(encoding="utf-8"))["example-electrical-inas-narrow, 27 Dec"]
seen, release = {}, oh.real_release


def keep(*args, **kw):
    seen.update(args=args, kw=kw, result=release(*args, **kw))
    return seen["result"]


for T in (77.0, 100.0):
    oh.real_release = keep
    engine.evaluate_spec(dict(card, T_K=T))
    oh.real_release = release
    a, b = seen["result"], release(*seen["args"], **seen["kw"], dt_ps=0.5)
    check(f"13. real release at {T:g} K: half the time step moves the overlap by less than 0.002",
          abs(a.overlap - b.overlap) < 0.002, f"{a.overlap:.5f} vs {b.overlap:.5f}")

# 13d. a negative hold: the reference run of the release does not stop before the step has ended
gate_card = plain(yaml.safe_load((ROOT / "cards" / "composed" / "example-electrical-inas-gate.yaml")
                                 .read_text(encoding="utf-8"))["design"]["composed"])
gate_card = dict(gate_card, T_K=77.0, structure=dict(gate_card["structure"], params=dict(
    gate_card["structure"]["params"], kappa_ueV=500.0)), drive=dict(gate_card["drive"], params=dict(
        gate_card["drive"]["params"], open_rise_ps=5.0, hold_ps=-60.0)))
oh.real_release = keep
engine.evaluate_spec(gate_card)
oh.real_release = release
a = seen["result"]
ratio = a.light / a.regular_light
# cut short, the reference run gave 1.234
check("13. opening 60 ps before the end of the step: light over the reference run between 1.0 and 1.1", 1.0 < ratio < 1.1,
      f"{ratio:.3f}")

# 13e. all electron numbers of the dot (0 to 2 s, 0 to 4 p): real_release follows them, the step alone does not. The
# numbers were calculated with the levels of 27 December 2026, whose shear factor took the height for the semi-axis, and
# with the piezoelectric constant of InAs for the hop
import earlier_shear                                              # noqa: E402
from earlier_e14 import earlier_e14                                # noqa: E402

earlier_shear.put_back()
with earlier_e14():
    for T, new, old in ((77.0, (0.32860829, 0.97102021), (0.32851409, 0.97120100)), (90.0, (0.30122036, 0.96424569), None)):
        s = engine.evaluate_spec(dict(card, T_K=T))["scalars"]
        check(f"13. every electron number, {T:g} K: photons and overlap of the design notes to 1e-6",
              abs(s["B_first_lens"] - new[0]) <= 1e-6 and abs(s["hom_I"] - new[1]) <= 1e-6,
              f"{s['B_first_lens']:.8f}, {s['hom_I']:.8f}")
        if old:
            oh.real_release = lambda *a, **k: release(*a, **{**k, "all_states": False})
            s = engine.evaluate_spec(dict(card, T_K=T))["scalars"]
            oh.real_release = release
            check(f"13. {T:g} K without the added states: the numbers of before to 1e-6",
                  abs(s["B_first_lens"] - old[0]) <= 1e-6 and abs(s["hom_I"] - old[1]) <= 1e-6,
                  f"{s['B_first_lens']:.8f}, {s['hom_I']:.8f}")
    earlier_shear.as_now()
    oh.real_release = keep
    engine.evaluate_spec(dict(card, T_K=77.0))
    oh.real_release = release
    dot, contact, step, storage, T_K = seen["args"][:5]
    full = oh._Model(dot, replace(contact, leak_per_ns=0.0), step, storage, T_K, True)
check("13. six stored electrons: 45 configurations with every electron number, 18 without",
      len(full.configs) == 45 and len(oh._Model(dot, contact, step, storage, T_K).configs) == 18)
# contact and relaxation alone (no hole, no light, no leak) must end in the thermal numbers of the levels
for level in (-8.0, -44.0, -72.0):
    moved = replace(contact, leak_per_ns=0.0, fermi_offset_meV=contact.fermi_offset_meV + level)
    m = oh._Model(dot, moved, step, storage, T_K, True)
    k = oh._G * m.nc
    W = m.W[k:, k:] - np.diag(m.W[k:, k:].sum(axis=0))
    E = np.array([oh._energy(dot, step, c, oh._G) for c in m.configs])
    n = np.array([sum(c) for c in m.configs])
    ef = E[m.index[2, 4, 0]] - E[m.index[2, 3, 0]] + moved.fermi_offset_meV
    logs = np.log([comb(2, c[0]) * comb(4, c[1]) * comb(dot.d_places, c[2]) for c in m.configs]) - (E - ef * n) / (oh.KB * T_K)
    thermal = np.exp(logs - logs.max())
    thermal /= thermal.sum()
    got = np.linalg.lstsq(np.vstack([W, np.ones(m.nc)]), np.r_[np.zeros(m.nc), 1.0], rcond=None)[0]
    miss = float(np.abs(got - thermal).max())
    check(f"13. electron numbers at {level:g} meV settle to the thermal ones within 1e-8", miss <= 1e-8, f"{miss:.1e}")

# 14. the doped layer behind the dots against the stack solved at the spacing of the card, 8.82 nm between the dot centres
# (design notes, 27 Dec 2026; the table before was solved at 6.75 nm)
from fsim_core import gate_clock as gc                          # noqa: E402

# donors cm^-2, level meV, electrons left cm^-2, RC ps (None: not in the table)
TABLE = ((5e11, 0.0, 4.5e11, None), (5e11, -12.0, 3.6e11, 15.9), (5e11, -30.0, 2.2e11, 25.8), (5e11, -44.0, 1.1e11, 52.0),
         (5e11, -50.0, 6.0e10, None), (7.5e11, -44.0, 3.6e11, 15.6), (7.5e11, -12.0, 6.1e11, 9.4),
         (1e12, -44.0, 6.1e11, 9.2), (1e12, -12.0, 8.6e11, 6.6), (1e12, -50.0, 5.6e11, 10.0))
D = 8.82
miss = [abs(gc.layer_electrons(n, E, D) / left - 1.0) for n, E, left, _ in TABLE if left]
check("14. electrons left in the doped layer equal the solved table within 15 %", max(miss) <= 0.15, f"{max(miss):.3f}")
miss = [abs(gc.layer_rc_ps(gc.layer_electrons(n, E, D)) / rc - 1.0) for n, E, _, rc in TABLE if rc]
check("14. time constant of the layer equals the table within 10 %", max(miss) <= 0.10, f"{max(miss):.3f}")
check("14. at 6.75 nm spacing 5e11 donors cannot reach -44 meV, 1e12 can; the lowest level leaves 5e10",
      gc.lowest_level_meV(5e11) > -44.0 > gc.lowest_level_meV(1e12)
      and math.isclose(gc.layer_electrons(1e12, gc.lowest_level_meV(1e12)), 5e10),
      f"{gc.lowest_level_meV(5e11):.1f}, {gc.lowest_level_meV(1e12):.1f} meV")
# by hand: 5.7e-7 of 1/Q per 5e11 electrons at 0.8 eV is 0.456 ueV; 1e12 donors leave 9.55e11 electrons at level 0, 5e11 are
# in Q_closed: 0.456 x 0.91 = 0.41496 (before 27 Dec 2026: 0.046, a slip by a factor of ten)
check("14. donor loss: none up to 5e11, 0.415 ueV at 1e12, 0.456 more for each further 5e11",
      gc.donor_loss_ueV(0.0) == 0.0 and gc.donor_loss_ueV(5e11) == 0.0 and math.isclose(gc.donor_loss_ueV(1e12), 0.41496)
      and math.isclose(gc.donor_loss_ueV(1.5e12), 0.87096))

# 15. calculated shell factors: None and the oscillator values are the same model
case = photon_case(REFS["photon"][0])
dot0, contact0, step0, storage0 = case
dot0 = replace(dot0, stored=6)
equal = replace(dot0, U_hh_meV=dot0.U_ee_meV)          # equal orbitals: the defaults of ShellFactors
a = oh._attraction_B(dot0)
own = replace(ShellFactors(), hole_p=a[1] / a[0], hole_d=a[2] / a[0])
for name, d, factors in (("equal orbitals, default factors", equal, ShellFactors()),
                         ("unequal orbitals, its own hole factors", dot0, own)):
    x, y = (oh._Model(k, contact0, step0, storage0, 77.0, True) for k in (d, replace(d, factors=factors)))
    gaps = [np.abs(x.W - y.W).max(), np.abs(x.H - y.H).max(), abs(x.window - y.window),
            *(np.abs(l[2] - m[2]).max() for l, m in zip(x.lines, y.lines)),
            *(np.abs(l[3] - m[3]).max() for l, m in zip(x.lines, y.lines)),
            np.abs(x.matrix(5.0, True)[0] - y.matrix(5.0, True)[0]).max()]
    check(f"15. {name}: rates and lines of factors = None to 1e-12", max(gaps) <= 1e-12 and len(x.lines) == len(y.lines),
          f"{max(gaps):.1e}")
calc = replace(dot0, factors=ShellFactors(sp_direct=0.88, sp_exchange=0.25, pp=0.78, hole_p=0.87))
E = [oh._energy(calc, step0, (2, n, 0), oh._G) for n in (3, 4)]
check("15. the last p electron of six costs D_e + U_ee (2 sp + 3 pp)",
      abs(E[1] - E[0] - calc.D_e_meV - calc.U_ee_meV * (2 * (0.88 - 0.125) + 3 * 0.78)) <= 1e-9, f"{E[1] - E[0]:.4f}")
check("15. the same is D_e + 25/8 U_ee with the oscillator values", 2 * ShellFactors().sp + 3 * ShellFactors().pp == 25 / 8)
check("15. a p electron attracts the hole in B with hole_p U_eh",
      oh._attraction_B(calc)[1] == 0.87 * calc.U_eh_meV and oh._attraction_B(calc)[2] == 19 / 32 * calc.U_eh_meV)

# ------------------------------------------------------------------ 16. the piezoelectric constant of the host
# the spectral density of the hole line written out again: deformation potential 2 eV and piezoelectric coupling of a
# hole that moves d = 6.5 nm between two flat Gaussian orbitals of l = 5 nm, thickness 0.5 nm, by the midpoint rule


def density(e14, d=6.5e-9, l=5.0e-9, sz=0.5e-9):
    hbar, e, eps0 = 1.054571817e-34, 1.602176634e-19, 8.8541878128e-12
    rho, w = 5300.0, np.linspace(0.02, 60.0, 3000) * 1e12
    mu = (np.arange(2000) + 0.5) / 2000

    def form(c):
        out = []
        for part in np.array_split(w / c, 30):
            q = part[:, None]
            out.append(np.mean(2.0 * (1.0 - np.cos(q * d * mu)) * np.exp(-(q * l) ** 2 * (1.0 - mu**2) / 2.0
                                                                        - (q * sz * mu) ** 2), axis=1))
        return np.concatenate(out)

    fl, ft = form(4400.0), form(2600.0)
    dp = (2.0 * e) ** 2 / (4.0 * np.pi**2 * rho * hbar * 4400.0**5) * w**3 * fl
    pz = (e * e14 / (eps0 * 14.0)) ** 2 / (4.0 * np.pi**2 * rho * hbar) * w
    pz = pz * (12.0 / 35.0 / 4400.0**3 * fl + 16.0 / 35.0 / 2600.0**3 * ft)
    return hbar / e * 1e3 * w, dp, pz                     # meV, 1/s, 1/s


E_ac, dp, pz = density(0.045)
modes = (oh.os1.LOMode(43.0, 0.077), oh.os1.LOMode(30.0, 0.028))
own = oh.os1.hop_rates(None, 77.0, 63.0, 0.1, 5.0, extra_density=(E_ac, (dp + 4.0 * pz) * 1e-12), lo_modes=modes)
base = oh.hole_line(77.0, 63.0, 0.1)
double = oh.hole_line(77.0, 63.0, 0.1, e14=0.09)
got, want = double.rate(1.0), own.rate(1.0)
check("16. e14 doubled: the piezoelectric part of the spectral density is four times as large (rate at 1 meV, 0.1 %)",
      abs(got / want - 1.0) <= 1e-3 and abs(base.rate(1.0) / want - 1.0) > 0.05,
      f"{got:.6g} vs {want:.6g}, with 0.045: {base.rate(1.0):.6g}")
check("16. the default is e14 = 0.045 to the last bit",
      np.array_equal(base.r, oh.hole_line(77.0, 63.0, 0.1, e14=0.045).r)
      and np.array_equal(gc.hole_line(77.0, 63.0, 0.1, 6.5).r, oh.hole_line(77.0, 63.0, 0.1, distance_nm=6.5).r))
zero = (np.array([1.0, 30.0]), np.zeros(2))
for e14 in (0.045, 0.084):
    a = gc.hole_line(77.0, 63.0, 0.1, 6.5, zero, e14=e14)
    b = oh.hole_line(77.0, 63.0, 0.1, distance_nm=6.5, e14=e14)
    x = np.linspace(-40.0, 40.0, 161)
    worst = float(np.max(np.abs(a.rate(x) / b.rate(x) - 1.0)))
    check(f"16. e14 = {e14}: both copies of hole_line agree when the extra density is zero", worst <= 1e-9, f"{worst:.1e}")
    c = gc.hole_line(77.0, 63.0, 0.1, 6.5, e14=e14)
    check(f"16. e14 = {e14}: gate_clock passes it on when it delegates", np.array_equal(c.r, b.r))
for e14 in (0.0, -0.1):
    for name, fn in (("onehole_source", lambda v: oh.hole_line(77.0, 63.0, e14=v)),
                     ("gate_clock", lambda v: gc.hole_line(77.0, 63.0, 0.6, 6.5, zero, e14=v))):
        try:
            fn(e14)
            ok, det = False, "no error"
        except ValueError as exc:
            ok, det = str(exc).startswith("e14 "), str(exc)
        check(f"16. {name}.hole_line refuses e14 = {e14}", ok, det)
check("16. InAlAs on InP: 0.52 x 0.111 + 0.48 x 0.055 C/m^2", abs(oh.HOST_E14["InAlAs"] - (0.52 * 0.111 + 0.48 * 0.055)) < 5e-4)

print(f"\n{_N[1]}/{_N[0]} onehole_source checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
