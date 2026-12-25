"""Checks for the hole layer next to the dot and the cycle with all hole states (fsim_core/hole_layer.py).

Anchors the module did not produce: the Coulomb energy of Gaussian clouds, spin symmetry, the f-sum rule, the static
limit and the plasmon of a 2D gas, measured (Yan et al., arXiv:2212.10749) and published (Nielsen et al.,
arXiv:cond-mat/0507084) relaxation times, detailed balance, the ratio of partition functions, exact two-level runs,
an independent calculation of the exit time. Then reference values of the prototype scripts (port checks).

Run: python verify/verify_hole_layer.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"

import numpy as np                                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from fsim_core import hole_layer as hl                                        # noqa: E402
from fsim_core import oneway_source as osm                                    # noqa: E402
from fsim_core import swept_cavity as sc                                      # noqa: E402
from fsim_core.compose import ensure_loaded                                   # noqa: E402
from fsim_core.compose import registry as R                                   # noqa: E402

ensure_loaded()
RESULTS = []
T0 = time.time()
C = 1439.96 / 12.5
HB, KB = hl.HBAR, hl.KB


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "") + f"  [{time.time() - T0:.0f} s]",
          flush=True)


def close(values, refs, tol):
    return all(abs(a - r) <= tol * abs(r) for a, r in zip(values, refs))


@lru_cache(maxsize=None)
def dot(d, T):
    """(phonon card, dot linewidth in ueV, level energies) of the InGaAsP/InP card, d x 5 nm."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": 5.0}, float(T))
    return em.phonon, em.gamma_star_ns * sc.HBAR / 1000.0, em.solved.energies


def states(U, gap, order, height=5.0):
    return hl.hole_states(U, gap, height, *hl.LEVEL_ORDERS[order])


def U_of_length(l, height, eps):
    return float(hl._coulomb(l, height, eps, 1)[0][0, 0, 0, 0])


# ------------------------------------------------------------------ 1. Coulomb integrals in the flat limit
l = 4.0
V = hl._coulomb(l, 1e-3, 12.5)[0]
s, px = hl._ORB.index((0, 0)), hl._ORB.index((1, 0))
vss = V[s, s, s, s]
want = np.sqrt(np.pi / 2.0) * C / l
check("1 h -> 0: V_ssss = sqrt(pi/2) C / l", abs(vss / want - 1.0) <= 1e-3, f"{vss:.4f} vs {want:.4f} meV")
direct, exchange = V[s, s, px, px] / vss, V[s, px, px, s] / vss
check("1 s-p direct 0.75 and exchange 0.25 of V_ssss", abs(direct - 0.75) <= 1e-3 and abs(exchange - 0.25) <= 1e-3,
      f"{direct:.5f}, {exchange:.5f}")

# ------------------------------------------------------------------ 2. spin symmetry and the sum of line weights
st = states(22.55, 41.6, "intermediate")
e33, e42 = st.sector(6, 3, False)[0], st.sector(6, 4, False)[0]
gap = float(np.abs(e33 - e42[0]).min())                # the S_z = 1 ground state has S >= 1
check("2 lowest S = 1 level is the same in sectors (3,3) and (4,2)", gap <= 1e-8 and e42[0] > e33[0] + 1e-6,
      f"{e42[0] - e33[0]:.4f} meV above the singlet, mismatch {gap:.1e}")
ground = st.sector(6, 3, True)[1][:, 0]
occupation = float(ground @ (np.kron(hl._emat(3)[0, 0], np.eye(20)) @ ground))
total = sum(w for _, w, _ in st.lines(6, weight_min=0.0))
check("2 line weights sum to the s occupation of the start state", abs(total - occupation) <= 1e-8,
      f"{total:.8f} vs {occupation:.8f}")

# ------------------------------------------------------------------ 3. sum rule and static limit
n_nm2, q, m = 0.01, 0.25, 0.15
resp = hl.response(hl.HoleLayer(1e12, collision_meV=0.3), 77.0)
E = np.arange(0.05, 200.0, 0.1)
free = np.array([-resp.chi0(q, e + 0.3j).imag for e in E])
inter = np.array([resp.loss([q], e)[0] for e in E])
want = np.pi * n_nm2 * 2.0 * hl._HB2_2M0 * q * q / (2.0 * m)
for name, y in (("free", free), ("interacting", inter)):
    got = float((E * y).sum() * 0.1)
    check(f"3 f-sum rule, {name} layer", abs(got / want - 1.0) <= 0.02, f"ratio {got / want:.4f}")
dndmu = m / (np.pi * 2.0 * hl._HB2_2M0) / (1.0 + np.exp(-resp.mu_meV / (KB * 77.0)))
for name, z in (("z = 0", 0), ("grid sum, z -> 0", 1e-6 + 2e-2j)):
    got = float(np.real(resp.chi0(0.02, z)))
    check(f"3 static limit chi0(q -> 0) = -dn/dmu, {name}", abs(got / -dndmu - 1.0) <= 0.01, f"ratio {got / -dndmu:.4f}")

# ------------------------------------------------------------------ 4. plasmon
resp = hl.response(hl.HoleLayer(1e12, collision_meV=1.0), 77.0)
es = np.linspace(2.0, 40.0, 153)
peak = es[int(np.argmax([resp.loss([0.05], e)[0] for e in es]))]
F = hl._fzz(0.05, 4.0, 4.0, 0.0)[0]
want = np.sqrt(2.0 * np.pi * C * n_nm2 * 0.05 * F * 2.0 * hl._HB2_2M0 / m)
check("4 plasmon at q = 0.05 /nm, 1e12", abs(peak / want - 1.0) <= 0.15, f"{peak:.2f} vs {want:.2f} meV")

# ------------------------------------------------------------------ 5. measured single-hole relaxation in GaAs
U = U_of_length(5.0, 7.0, 12.9)                        # l = 5 nm, height 7 nm
for gap, ref, measured in ((2.9, 66.0, 47.0), (4.36, 270.0, 161.0)):
    one = hl.hole_states(U, gap, 7.0, eps_r=12.9)
    G = hl.jump_rates(one, 1, 1, False, 4.0, material="GaAs")[1]
    t = 2.0 / (G[1, 0] + G[2, 0])
    check(f"5 GaAs hole p -> s at {gap} meV against {measured:.0f} ps (Yan et al.)",
          measured / 2.0 <= t <= 2.0 * measured, f"{t:.0f} ps, prototype about {ref:.0f}")

# ------------------------------------------------------------------ 6. relaxation by a layer in the dot plane
lg = float(np.sqrt(2.0 * hl._HB2_2M0 / 0.232 / 30.0))
one = hl.hole_states(U_of_length(lg, 3.0, 10.2), 30.0, 3.0, eps_r=10.2)
plane = hl.HoleLayer(1e11, distance_nm=0.0, width_nm=3.0, mass=0.232, collision_meV=4.0, eps_r=10.2)
G = hl.jump_rates(one, 1, 1, False, 300.0, layer=plane, material=None)[1]
t = 2.0 / (G[1, 0] + G[2, 0])
check("6 30 meV hole relaxation with the layer in the dot plane below 1 ps (Nielsen et al.)", t < 1.0, f"{t:.3f} ps")

# ------------------------------------------------------------------ 7. detailed balance and conservation
st = states(22.55, 41.6, "intermediate")
layer = hl.HoleLayer(1e12)
E, G = hl.jump_rates(st, 6, 3, True, 150.0, layer=layer)
b = np.exp(-(E - E[0]) / (KB * 150.0))
flow = G * b[:, None]
worst = float(np.abs(flow - flow.T).max() / flow.max())
check("7 detailed balance of the jump matrix", worst <= 1e-12 and G.min() >= 0.0, f"worst {worst:.1e}")
ph, width, _ = dot(15, 77)
optical = osm.hop_rates(ph, 77.0, width, extra_width_meV=0.1, phonon_factor=1.0)
photon, electron = hl.stored_photons(st, 6, 77.0, optical, st.lines(6)[0][0], [0.0, 1.0, 45.0, 1e4], layer=layer,
                                     kappa_int_ueV=0.0, leak_ueV=0.0, ecut_meV=1e4, weight_min=0.0)
total = photon + electron
check("7 without losses photon + electron stays 1", np.abs(total - 1.0).max() <= 1e-9 and photon[0] < 1e-12,
      f"worst {np.abs(total - 1.0).max():.1e}, photon at 45 ps {photon[2]:.3f}")

# ------------------------------------------------------------------ 8. long times: ratio of partition functions
T = 77.0
S = hl._tensor(st, T, hl.response(layer, T), "InP")
ei, vi = st.sector(6, 3, True)
ef, vf = st.sector(5, 2, False)
hw = st._ground(6, True) - st._ground(5, False) + st.lines(6)[0][0]
K = hl._cycle_matrix(hl._jump_matrix(ei, vi, 3, 3, S, T), hl._jump_matrix(ef, vf, 2, 3, S, T),
                     hl._amplitudes(vf, 3, 3, vi) ** 2, ei[None] - ef[:, None] - hw, optical, T, 289.0, 0.0, 0.0)
P0 = np.zeros(ei.size + ef.size)
P0[:ei.size] = np.exp(-(ei - ei[0]) / (KB * T))
P0 /= P0.sum()
photon = hl._evolve(K, np.concatenate([ei, ef + hw]), T, P0, ei.size, np.array([1e8]))[0][0]
ZI, ZF = np.exp(-(ei - ei[0]) / (KB * T)).sum(), np.exp(-(ef + hw - ei[0]) / (KB * T)).sum()
check("8 lossless long-time photon share = Z_final / (Z_start + Z_final)", abs(photon - ZF / (ZI + ZF)) <= 1e-3,
      f"{photon:.5f} vs {ZF / (ZI + ZF):.5f}")

# ------------------------------------------------------------------ 9. two-level limit against exact runs
ph20, width20, _ = dot(20, 77)
rates20 = osm.hop_rates(ph20, 77.0, width20, extra_width_meV=0.1, phonon_factor=1.0)
s_ = np.linspace(0.0, 100.0, 4001)
for tref, ref in ((7.0, 0.840), (20.0, 0.805), (50.0, 0.681)):
    ret = 0.02 if tref < 10 else 0.0
    G_f = np.array([[0.0, 1.0 / tref], [ret / tref, 0.0]])          # V <-> F
    K = hl._cycle_matrix(np.zeros((1, 1)), G_f, np.array([[2.0], [0.0]]), np.zeros((2, 1)), rates20, 77.0, 176.0,
                         1.2, 0.2)
    levels = np.array([0.0, 0.0, KB * 77.0 * np.log(ret) if ret else -600.0])
    if ret:
        photon = hl._evolve(K, levels, 77.0, np.array([1.0, 0.0, 0.0]), 1, 100.0 - s_)[0]
    else:                                                           # one way: no detailed balance to use
        from scipy.linalg import expm
        U_ = expm(K * (s_[1] - s_[0]))
        p, out = np.array([1.0, 0.0, 0.0]), []
        for _ in s_:
            out.append(p[1] + p[2])
            p = U_ @ p
        photon = np.array(out)[::-1]
    got = float(np.trapezoid(0.1 * np.exp(-0.1 * s_) * photon, s_))  # electron arrives in 10 ps
    check(f"9 two levels, refill {tref:g} ps, 77 K", abs(got - ref) <= 0.04, f"{got:.3f} vs exact {ref}")

# ------------------------------------------------------------------ 10. an independent calculation of the exit time
other = hl.hole_states(30.8, 32.5, 5.0, *hl.LEVEL_ORDERS["hard_wall"])
for p, ref in ((1e11, 45.0), (3e11, 13.8), (1e12, 6.9)):
    t = hl.exit_times(other, 77.0, hl.HoleLayer(p))[0][2]
    check(f"10 main line exit time, 77 K, {p:.0e} cm^-2", ref / 2.0 <= t <= 2.0 * ref,
          f"{t:.1f} vs {ref} ps, l {other.length_nm:.2f} nm")

# ------------------------------------------------------------------ 11. lines of the prototype
st = states(22.55, 41.6, "equal")
check("11 length of the 15 x 5 nm dot", close([st.length_nm], [5.601], 0.03), f"{st.length_nm:.4f} nm")
for order, refs in (("equal", ((-29.50, 0.507), (-42.72, 0.474))),
                    ("intermediate", ((-31.65, 0.731), (-46.48, 0.258))),
                    ("hard_wall", ((-32.74, 0.859), (-51.77, 0.133)))):
    got = states(22.55, 41.6, order).lines(6)
    ok = len(got) >= 2 and all(abs(g[0] - r[0]) <= 0.05 and close([g[1]], [r[1]], 0.03) for g, r in zip(got, refs))
    check(f"11 lines, {order}", ok, ", ".join(f"{g[1]:.3f} at {g[0]:.2f}" for g in got[:2]))

# ------------------------------------------------------------------ 12. exit times of the prototype
# references 12, 15, 16: the prototypes with their static response corrected (spec, addendum 1)
CASES = (("15 intermediate", (22.55, 41.6, "intermediate"), ((77, (6.01, 2.00)), (150, (5.48, 1.41)))),
         ("13 hard wall", (25.17, 53.3, "hard_wall"), ((77, (6.25, 5.54)), (150, (5.88, 3.17)))))
for name, args, rows in CASES:
    for T, refs in rows:
        got = [x[2] for x in hl.exit_times(states(*args), float(T), hl.HoleLayer(1e12))]
        check(f"12 exit times with the layer, {name}, {T} K", close(got, refs, 0.03),
              f"{got[0]:.2f} and {got[1]:.2f} vs {refs[0]} and {refs[1]} ps")
got = [x[2] for x in hl.exit_times(states(22.55, 41.6, "intermediate"), 77.0)]
check("12 exit times without a layer, 15 intermediate, 77 K", close(got, (1.4e5, 14.75), 0.03),
      f"{got[0]:.3g} and {got[1]:.2f} ps")

# ------------------------------------------------------------------ 13, 14. loss and density under the dot
resp = hl.response(hl.HoleLayer(1e12), 77.0)
for q, e, ref in ((0.1, 10.0, 4.681e-5), (0.2, 20.0, 1.241e-4), (0.3, 30.0, 1.925e-4)):
    got = float(resp.loss([q], e)[0])
    check(f"13 loss at q {q}, E {e:g} meV", close([got], [ref], 0.03), f"{got:.4e} vs {ref:.3e}")
for p, ref in ((1e12, 3.36e11), (3e12, 2.26e12)):
    _, n, felt = hl.density_under_dot(hl.HoleLayer(p), 77.0)
    check(f"14 density under the dot, layer {p:.0e}", close([n[0]], [ref], 0.10),
          f"{n[0]:.3g} vs {ref:.3g} at the centre, felt {felt:.3g}")

# ------------------------------------------------------------------ 15. screened pair and layer noise
ph, width, en = dot(15, 77)
bare = replace(osm.dot_pair(en, 5.0), tunnel_meV=0.2)
layer = hl.HoleLayer(1e12)
pair = hl.screened_pair(bare, layer, 77.0, 5.0)
check("15 lock of the 15 x 5 nm pair, bare and screened",
      abs(bare.lock_meV - 24.81) <= 0.1 and abs(pair.lock_meV - 23.72) <= 0.1,
      f"{bare.lock_meV:.2f} to {pair.lock_meV:.2f} meV")
E, J = hl.hop_noise(bare, layer, 77.0, 5.0)
lam = float(HB * np.trapezoid(J / E, E))
check("15 reorganisation energy of the layer in a hop", close([lam], [0.541], 0.04), f"{lam:.3f} meV")
rates = osm.hop_rates(ph, 77.0, width, extra_density=(E, J))
ratio = rates.rate(-pair.lock_meV) / rates.rate(0.0)
check("15 R(-lock) / R(0)", close([ratio], [5.30e-5], 0.05), f"{ratio:.3e}")

# ------------------------------------------------------------------ 16. joint results
for d, T, hold, refs, p1, g2 in ((15, 77, 45.0, (0.776, 0.823, 0.827), 0.9949, 0.0010),
                                 (13, 150, 70.0, (0.648, 0.697, 0.697), 0.9804, 0.0065)):
    ph, width, en = dot(d, T)
    pair = hl.screened_pair(replace(osm.dot_pair(en, 5.0), tunnel_meV=0.2), layer, float(T), 5.0)
    clock = osm.Clock(osm.staircase(pair, 3), hold_ps=hold)
    for order, ref in zip(hl.LEVEL_ORDERS, refs):
        r = hl.layer_source(ph, T, width, en, 5.0, clock, layer, level_order=order, deplete=False, lo=False)
        ok = abs(r.stored - ref) <= 0.015 and abs(r.p1 - p1) <= 0.005 and abs(r.g2 - g2) <= 0.2 * g2
        check(f"16 {d} x 5 nm, {T} K, 1e12, {hold:g} ps, {order}", ok,
              f"stored {r.stored:.3f} vs {ref}, p1 {r.p1:.4f} vs {p1}, g2 {r.g2:.5f} vs {g2}, "
              f"line {r.line_weight:.2f} at {r.line_meV:.1f}, refill {r.refill_ps:.1f} ps")

r = hl.layer_source(ph, 150, width, en, 5.0, clock, layer)
check("16 deplete=True runs: density felt below the nominal one, with a note",
      r.density_felt_cm2 < 1e12 and 0.0 < r.leaving < r.stored < 1.0 and any("deplete" in n for n in r.notes),
      f"felt {r.density_felt_cm2:.3g}, stored {r.stored:.3f}, leaving {r.leaving:.3f}")

on = hl.layer_source(ph, 150, width, en, 5.0, clock, layer, deplete=False, diameter_nm=13.0)
off = hl.layer_source(ph, 150, width, en, 5.0, clock, layer, deplete=False, lo=False)
auto = hl.layer_source(ph, 150, width, en, 5.0, clock, layer, deplete=False)
check("LO phonons in layer_source: more doubles, diameter noted when not given",
      on.g2 > off.g2 and any("LO" in n for n in on.notes) and not any("LO" in n for n in off.notes)
      and any("diameter_nm not given" in n for n in auto.notes) and
      not any("diameter_nm not given" in n for n in on.notes),
      f"13 x 5 nm, 150 K, 70 ps: g2 {off.g2:.4f} without, {on.g2:.4f} with LO, p1 {off.p1:.4f} to {on.p1:.4f}")

# ------------------------------------------------------------------ 17. hop_rates without extra density
# values recorded from oneway_source.py before extra_density was added
BEFORE = (((None, 77.0, 20.0), (6.978960860781608e-06, 10.362623620357454, 0.029019923155774348, 4840.531624779234)),
          (("dot", 150.0, None), (5.175309263711307e-05, 2.7388251386613884, 0.09698078648403298, 4840.528587106752)))
ok, detail = True, []
for (which, T, width), ref in BEFORE:
    ph, w_dot, _ = dot(15, 150)
    for kw in ({}, {"extra_density": None}):
        h = osm.hop_rates(None if which is None else ph, T, w_dot if width is None else width, **kw)
        got = (h.rate(-24.0), h.rate(0.0), h.rate(5.0), float(h.r.sum()))
        ok = ok and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(got, ref))   # numpy versions
        detail = [a - b for a, b in zip(got, ref)]
check("17 extra_density=None matches the version before to 1e-9", ok, f"last differences {detail}")

# ------------------------------------------------------------------ 18. errors
ph, width, en = dot(15, 77)
clock = osm.Clock((0.0,))
good = hl.HoleLayer(1e12)


def source(layer=good, T=77.0, **kw):
    return hl.layer_source(ph, T, width, en, 5.0, clock, layer, **kw)


BAD = [("density_cm2", lambda: source(hl.HoleLayer(-1.0))),
       ("density_cm2", lambda: hl.response(hl.HoleLayer(1e14), 77.0)),
       ("distance_nm", lambda: source(hl.HoleLayer(1e12, distance_nm=4.0))),
       ("distance_nm", lambda: hl.exit_times(states(22.55, 41.6, "equal"), 77.0, hl.HoleLayer(1e12, 4.0))),
       ("level_order", lambda: source(level_order="soft")),
       ("T_K", lambda: source(T=0.0)),
       ("T_K", lambda: hl.response(good, -1.0))]
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("18 bad inputs raise ValueError naming the parameter", not missed,
      f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

# arrivals against count: same generator
pair = osm.dot_pair(en, 5.0)
rates = osm.hop_rates(ph, 77.0, width)
p_e = osm.shell_numbers(pair.U_inj_meV, pair.inj_gap_meV, 77.0, 2)
p_h = osm.shell_numbers(pair.U_hh_meV, pair.hole_gap_meV, 77.0, 6)
clock = osm.Clock(osm.staircase(pair, 3))
count = osm.count(pair, rates, clock, p_e, p_h)
_, prob = osm.arrivals(pair, rates, clock, p_e, p_h)
check("arrivals: total = 1 - p0 less the electrons still in B", prob.min() >= -1e-12 and
      -1e-9 <= (1.0 - count.p0) - prob.sum() <= 2e-2, f"{prob.sum():.5f} vs 1 - p0 = {1.0 - count.p0:.5f}")

# ------------------------------------------------------------------ 19. one electron in the injector
# references of the spec (addendum 2): 1e12, nominal density, tunnel 0.3 meV, 3 x 70 ps, residue 1e-3, LO modes on. The
# 77 K ratio is from a third code with undamped LO modes: the prototype's damping breaks detailed balance that far out.
ROWS = ((13, 5.0, 77, 6.16e5, 0.990, 0.00027), (13, 5.0, 150, 16342.0, 0.987, 0.00041),
        (13, 5.0, 230, 2083.0, 0.965, 0.00059), (13, 5.0, 300, 692.0, 0.940, 0.00075),
        (10, 7.0, 300, 133.0, 0.908, 0.00096))
layer = hl.HoleLayer(1e12)
for d, h, T, r_ref, p1, g2 in ROWS:
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": h}, float(T))
    ph, width, en = em.phonon, em.gamma_star_ns * sc.HBAR / 1000.0, em.solved.energies
    bare = replace(osm.dot_pair(en, h), tunnel_meV=0.3)
    modes = osm.lo_modes(osm.lateral_width_nm(bare.U_ee_meV, h), h, float(d))
    drain = osm.hop_rates(ph, T, width, lo_modes=modes)
    rates = osm.hop_rates(ph, T, width, extra_density=hl.hop_noise(bare, layer, float(T), h), lo_modes=modes)
    pair = hl.screened_pair(bare, layer, float(T), h)
    clock = osm.Clock(osm.staircase(pair, 3, electrons=1), hold_ps=70.0)
    p_e, ratio = osm.emptied_injector(bare, drain, 1e-3)
    c = osm.count(pair, rates, clock, p_e, osm.shell_numbers(bare.U_hh_meV, bare.hole_gap_meV, T, 6))
    check(f"19 drain ratio, {d} x {h:g} nm, {T} K", abs(ratio / r_ref - 1.0) <= 0.25, f"{ratio:.3g} vs {r_ref:.3g}")
    check(f"19 counting with one electron, {d} x {h:g} nm, {T} K", abs(c.p1 - p1) <= 0.01 and
          abs(c.g2 - g2) <= 0.12 * g2, f"p1 {c.p1:.4f} vs {p1}, g2 {c.g2:.5f} vs {g2}")

# layer_source takes the distribution (the last row's dot)
a = hl.layer_source(ph, T, width, en, h, clock, layer, tunnel_meV=0.3, deplete=False, diameter_nm=float(d),
                    p_electrons=p_e)
check("19 layer_source with p_electrons counts like count", a.p1 == c.p1 and a.p2 == c.p2 and a.g2 == c.g2,
      f"p1 {a.p1:.4f}, g2 {a.g2:.5f}, stored {a.stored:.3f}")
two = osm.shell_numbers(bare.U_inj_meV, bare.inj_gap_meV, T, 2)
kw = dict(tunnel_meV=0.3, deplete=False, diameter_nm=float(d))
a = hl.layer_source(ph, T, width, en, h, clock, layer, **kw)
b = hl.layer_source(ph, T, width, en, h, clock, layer, p_electrons=two, **kw)
check("19 p_electrons=None is the thermal injector, bit-identical", a == b, f"p1 {a.p1:.4f}, g2 {a.g2:.4f}")

# ------------------------------------------------------------------ 20. level spread of a suddenly added electron
for d, h, T, order, N, mean, spread in ((13, 5.0, 230, "intermediate", 6, 3.2, 8.5),
                                        (13, 5.0, 230, "intermediate", 5, 2.3, 8.5),
                                        (10, 7.0, 300, "hard_wall", 6, 2.3, 9.6)):
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": h}, float(T))
    en = em.solved.energies
    st = states(en["U_hh"], 0.5 * en["D_h"], order, h)
    got = hl.level_spread(st, N, float(T))
    check(f"20 level spread, {d} x {h:g} nm, {T} K, {order}, N = {N}",
          abs(got[0] - mean) <= 0.3 and abs(got[1] - spread) <= 0.3,
          f"mean {got[0]:+.2f} vs {mean:+}, spread {got[1]:.2f} vs {spread}")

# ------------------------------------------------------------------ 21. two-way hole contact
em = R.get("material", "ingaasp_inp").build({"diameter_nm": 13.0, "height_nm": 5.0}, 77.0)
ph, width, en = em.phonon, em.gamma_star_ns * sc.HBAR / 1000.0, em.solved.energies
bare = replace(osm.dot_pair(en, 5.0, 8.0), tunnel_meV=0.2)
layer = hl.HoleLayer(3e12, 6.1)
st = states(en["U_hh"], bare.hole_gap_meV, "intermediate")
felt = hl.density_under_dot(layer, 77.0, injector_distance_nm=13.0, dot_height_nm=5.0,
                            transition_length_nm=st.length_nm)[2]
resp = hl.response(layer, 77.0, felt)
pair = hl.screened_pair(bare, replace(layer, density_cm2=felt), 77.0, 5.0, 8.0)
clock = osm.Clock((0.0,), hold_ps=60.0, off_meV=-40.0)
contact = osm.HoleContact(10.0)
kw = dict(barrier_nm=8.0, diameter_nm=13.0)
res = hl.layer_source(ph, 77, width, en, 5.0, clock, layer, hole_contact=contact, **kw)

# the same sum, done here
modes = osm.lo_modes(osm.lateral_width_nm(bare.U_ee_meV, 5.0), 5.0, 13.0, 8.0)
rates = osm.hop_rates(ph, 77.0, width, extra_density=hl._noise(bare, resp, 5.0, 8.0), lo_modes=modes)
p_e = osm.shell_numbers(bare.U_inj_meV, bare.inj_gap_meV, 77.0, 2)
t_arrive, arrive = osm.arrivals(pair, rates, clock, p_e, osm.contact_holes(pair, contact, 77.0), hole_contact=contact)
optical = osm.hop_rates(ph, 77.0, width, extra_width_meV=0.1, phonon_factor=1.0)
S = hl._tensor(st, 77.0, resp, "InP")
wait = np.clip(60.0 + clock.open_delay_ps - t_arrive, 0.0, None)
total = 0.0
for N in (5, 6, 7):
    if arrive[:, N].sum() < 3e-3:
        continue
    system = hl._System(st, N, 77.0, S, ecut_meV=max(55.0, 5.5 * KB * 77.0))
    total += arrive[:, N] @ system.run(optical, res.cavity_meV, wait, 289.0, 1.0, 0.2)[0]
check("21 with a contact the photon is made with six holes", res.holes_at_photon[6] > 0.95
      and abs(sum(res.holes_at_photon) - 1.0) <= 1e-9 and any("hole contact" in n for n in res.notes),
      f"holes_at_photon[6] = {res.holes_at_photon[6]:.4f}, p1 {res.p1:.4f}, g2 {res.g2:.5f}")
check("21 leaving = 0.955 x the arrival-weighted stored photons", abs(res.leaving / (0.955 * total) - 1.0) <= 0.02,
      f"{res.leaving:.4f} vs {0.955 * total:.4f}")
plain = hl.layer_source(ph, 77, width, en, 5.0, clock, layer, **kw)
again = hl.layer_source(ph, 77, width, en, 5.0, clock, layer, hole_contact=None, **kw)
p_h = osm.shell_numbers(bare.U_hh_meV, bare.hole_gap_meV, 77.0, 6)
c = osm.count(pair, rates, clock, p_e, p_h)
check("21 without a contact the count is the old one", plain == again and (plain.p1, plain.p2) == (c.p1, c.p2)
      and abs(sum(plain.holes_at_photon) - 1.0) <= 1e-9 and not any("hole contact" in n for n in plain.notes),
      f"p1 {plain.p1:.4f}, stored {plain.stored:.3f}, six holes {plain.holes_at_photon[6]:.3f}")

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} hole layer checks passed in {time.time() - T0:.0f} s")
sys.exit(0 if n_ok == len(RESULTS) else 1)
