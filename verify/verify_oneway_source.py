"""Checks for the clock cycle of the one-way single-photon source (fsim_core/oneway_source.py).

Anchors are numbers the module did not produce: the far-field Coulomb law, tunnel splittings checked against a
finite-difference solution, shell occupations and the pair, counting and whole-cycle values of independent scripts,
detailed balance, the sum rule and the Lorentzian limit of the line shape, oneway_cavity.run for a single fast start,
and probability budgets.

Run: python verify/verify_oneway_source.py   (exit 0 iff all pass)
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
from scipy.linalg import expm                                                 # noqa: E402
from scipy.special import iv                                                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from fsim_core import oneway_cavity as ow                                     # noqa: E402
from fsim_core import oneway_source as osm                                    # noqa: E402
from fsim_core import swept_cavity as sc                                      # noqa: E402
from fsim_core.compose import ensure_loaded                                   # noqa: E402
from fsim_core.compose import registry as R                                   # noqa: E402

ensure_loaded()
RESULTS = []
BUDGET = []                                            # (label, sum - p_loaded) of every whole-cycle run
T0 = time.time()


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "") + f"  [{time.time() - T0:.0f} s]",
          flush=True)


# ------------------------------------------------------------------ the dots of the simulator's InGaAsP/InP card
@lru_cache(maxsize=None)
def dot(d, T):
    """(phonon card, dot linewidth in ueV, DotPair with the pair's own tunnel coupling)."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": 5.0}, float(T))
    width = em.gamma_star_ns * sc.HBAR / 1000.0
    return em.phonon, width, osm.dot_pair(em.solved.energies, 5.0, barrier_nm=7.0)


@lru_cache(maxsize=None)
def setup(d, T):
    """(phonons, width, pair with the tunnel coupling of the reference tables, rates, p_electrons, p_holes)."""
    ph, width, pair = dot(d, T)
    pair = replace(pair, tunnel_meV=min(pair.tunnel_meV, 0.35 * (width / 1000.0 + 0.6)))
    rates = osm.hop_rates(ph, T, width)
    p_e = osm.shell_numbers(pair.U_inj_meV, pair.inj_gap_meV, T, 2)
    p_h = osm.shell_numbers(pair.U_hh_meV, pair.hole_gap_meV, T, 6)
    return ph, width, pair, rates, p_e, p_h


@lru_cache(maxsize=None)
def dot_bath(d, T):
    ph, width, _ = dot(d, T)
    return sc.bath(ph, T, dt_ps=0.2, memory_ps=12, width_ueV=width, cutoff_meV=5)


def clock_for(pair, steps, hold):
    return osm.Clock(osm.staircase(pair, steps), hold_ps=hold)


CAVITY = ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, kappa_int_ueV=1.0, kappa_closed_ueV=0.2, tail_ps=62.7)


def cycle(label, d, T, steps, hold, **kw):
    _, _, pair, rates, p_e, p_h = setup(d, T)
    t = time.time()
    r = osm.run_source(dot_bath(d, T), pair, rates, clock_for(pair, steps, hold), CAVITY, p_electrons=p_e,
                       p_holes=p_h, **kw)
    BUDGET.append((label, r.photons + r.lost_inside + r.lost_electron + r.not_injected + r.left_at_end - r.p_loaded))
    return r, time.time() - t


# ------------------------------------------------------------------ 1. energies and tunnelling
C = 1439.96 / 12.5
l = 9.0
v0 = osm.coulomb_meV(l, 0.0)
check("1 V(l, 0) = C sqrt(pi/2) / l", abs(v0 / (C * np.sqrt(np.pi / 2.0) / l) - 1.0) <= 1e-12, f"{v0:.4f} meV")
far = osm.coulomb_meV(l, 200.0 * l)
check("1 V(l, z) -> C / z far away", abs(far / (C / (200.0 * l)) - 1.0) <= 1e-4, f"{far:.6f} meV")
for barrier, ref in ((5, 1.568), (7, 0.362), (9, 0.083)):
    t = osm.tunnel_coupling_meV(5.0, barrier, 256.0)
    check(f"1 tunnel coupling, barrier {barrier} nm", abs(t / ref - 1.0) <= 0.02, f"{t:.4f} vs {ref} meV")
for d, refs in ((15, (8.2, 11.1, 13.9, 25.1, 0.40)), (20, (7.7, 8.0, 10.3, 18.2, 0.37))):
    p = dot(d, 150)[2]
    got = (p.V_ee_meV, p.per_hole_meV, p.per_electron_meV, p.lock_meV, p.tunnel_meV)
    ok = all(abs(a - r) <= 0.02 * r for a, r in zip(got, refs))
    check(f"1 pair {d} x 5 nm at 150 K: V_ee, per_hole, per_electron, lock, tunnel", ok,
          "  ".join(f"{a:.3f} vs {r}" for a, r in zip(got, refs)))

# ------------------------------------------------------------------ 2. charge numbers
for T, ref in ((77, (0.11, 0.77, 0.11)), (150, (0.21, 0.55, 0.21)), (300, (0.24, 0.41, 0.24))):
    p = osm.shell_numbers(18.0, 25.4, T, 6)
    check(f"2 shells U 18, gap 25.4, {T} K", all(abs(a - r) <= 0.01 for a, r in zip(p[5:8], ref)) and
          abs(p.sum() - 1.0) <= 1e-12, f"{np.round(p[5:8], 4)} vs {ref}")
got = [osm.shell_numbers(22.6, 41.6, T, 6)[6] for T in (77, 150, 300)]
check("2 shells U 22.6, gap 41.6: P(6) at 77, 150, 300 K",
      all(abs(a - r) <= 0.01 for a, r in zip(got, (0.93, 0.64, 0.45))), f"{np.round(got, 4)} vs (0.93, 0.64, 0.45)")

# ------------------------------------------------------------------ 3. line shape
for T, tol in ((77, 0.3), (150, 0.1), (300, 0.1)):
    rates = setup(15, T)[3]
    db = sc.KB / 1000.0 * T * np.log(rates.rate(10.0) / rates.rate(-10.0))
    total = np.trapezoid(rates.r, rates.x_meV) / (2.0 * np.pi / osm.HBAR_MEV)
    check(f"3 detailed balance at 10 meV, {T} K", abs(db - 10.0) <= tol, f"{db:.4f} meV")
    check(f"3 sum rule, {T} K", abs(total - 1.0) <= 0.01, f"integral / (2 pi / hbar) = {total:.5f}")
# a narrow line decays slowly: a time integral that stops too early leaves ripples that break the balance
for T, extra in ((20, 0.1), (77, 0.1), (20, 0.05), (77, 0.05)):
    ph, width, _ = dot(15, T)
    rates = osm.hop_rates(ph, T, width, extra_width_meV=extra)
    db = sc.KB / 1000.0 * T * np.log(rates.rate(10.0) / rates.rate(-10.0))
    check(f"3 detailed balance at 10 meV, {T} K, extra width {extra} meV", abs(db - 10.0) <= 0.1, f"{db:.4f} meV")
t = time.time()
rates = osm.hop_rates(None, 300.0, 400.0, cutoff_meV=100.0)
took = time.time() - t
want = 4.0 / (osm.HBAR_MEV * 1.0)                       # full width 0.4 + 0.6 meV
check("3 no phonons, large cutoff: Lorentzian peak 4 / (hbar w)", abs(rates.rate(0.0) / want - 1.0) <= 0.01,
      f"{rates.rate(0.0):.4f} vs {want:.4f}, {took:.2f} s")
check("3 rates are not negative and take under 2 s", rates.r.min() >= 0.0 and took < 2.0, f"{took:.2f} s")

# ------------------------------------------------------------------ 4. limits of the counting
_, _, pair, rates, p_e, p_h = setup(15, 150)
down = clock_for(pair, 3, 45.0)
base = osm.count(pair, rates, down, p_e, p_h)
r = osm.count(replace(pair, tunnel_meV=0.0), rates, down, p_e, p_h)
check("4 no tunnelling: p0 = 1", abs(r.p0 - 1.0) <= 1e-12, f"{r.p0:.12f}")
r = osm.count(pair, rates, osm.Clock((-100.0,)), p_e, p_h)
check("4 one level far below: p0 > 0.999", r.p0 > 0.999, f"{r.p0:.6f}")
up_shift = osm.Clock(tuple(x + pair.per_electron_meV for x in down.levels_meV), hold_ps=45.0)
r = osm.count(pair, rates, up_shift, [0.0, 1.0], p_h)
check("4 exactly one electron in the injector: p2 = 0", r.p2 <= 1e-12 and r.p1 > 0.5, f"p2 {r.p2:.1e}, p1 {r.p1:.4f}")
check("4 p0 + p1 + p2 = 1", abs(base.p0 + base.p1 + base.p2 - 1.0) <= 1e-9, f"{base.p0 + base.p1 + base.p2 - 1.0:.1e}")
r = osm.count(pair, rates, down, p_e, p_h, hole_contact_ps=1000.0)
check("4 a hole contact of 1 ns gives more doubles", r.p2 > base.p2, f"p2 {r.p2:.5f} vs {base.p2:.5f}")
r = osm.count(pair, rates, replace(down, levels_meV=down.levels_meV[::-1]), p_e, p_h)
check("4 stepping up gives at least five times more doubles", r.p2 >= 5.0 * base.p2,
      f"p2 {r.p2:.5f} up, {base.p2:.5f} down")

# ------------------------------------------------------------------ 5. reference values of the counting
for d, T, steps, hold, p1, g2 in ((15, 77, 3, 45, 0.998, None), (15, 150, 3, 45, 0.977, 0.0022),
                                  (15, 150, 1, 60, 0.633, 0.0017), (15, 300, 5, 30, 0.949, 0.0213),
                                  (20, 77, 3, 45, 0.990, 0.0007), (20, 150, 5, 30, 0.961, 0.0109),
                                  (20, 150, 1, 60, 0.535, 0.0132), (20, 300, 5, 30, 0.899, 0.0882)):
    _, _, pair, rates, p_e, p_h = setup(d, T)
    t = time.time()
    r = osm.count(pair, rates, clock_for(pair, steps, float(hold)), p_e, p_h)
    ok = abs(r.p1 - p1) <= 0.01 and (r.g2 < 3e-4 if g2 is None else abs(r.g2 - g2) <= 0.2 * g2 + 5e-4)
    check(f"5 {d} x 5 nm, {T} K, {steps} x {hold} ps", ok,
          f"p1 {r.p1:.4f} vs {p1}, g2 {r.g2:.5f} vs {'below 3e-4' if g2 is None else g2}, "
          f"mean photon time {r.mean_photon_time_ps:.1f} ps, run {time.time() - t:.1f} s")

# ------------------------------------------------------------------ 6. reference values of the whole cycle
EXACT = {}
for d, T, steps, hold, m_ref, n_ref in ((15, 77, 3, 45.0, 0.992, 0.832), (15, 150, 3, 45.0, 0.981, 0.773),
                                        (15, 300, 5, 30.0, 0.957, 0.610), (20, 77, 3, 45.0, 0.983, 0.812),
                                        (20, 150, 5, 30.0, 0.969, 0.701)):
    r, took = cycle(f"6 {d} {T}", d, T, steps, hold, exact_mixture=True)
    EXACT[d, T] = r
    check(f"6 whole cycle {d} x 5 nm, {T} K, {steps} x {hold:g} ps",
          abs(r.overlap - m_ref) <= 0.006 and abs(r.photons - n_ref) <= 0.012,
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}, {len(r.starts)} starts, "
          f"run {took:.1f} s")

# ------------------------------------------------------------------ 8. most likely start against the exact mixture
FAST = {}
for T, m_ref in ((77, 0.993), (150, 0.988)):
    r, took = cycle(f"8 15 {T}", 15, T, 3, 45.0)
    FAST[T] = r
    e = EXACT[15, T]
    check(f"6 most likely start, 15 x 5 nm, {T} K", abs(r.overlap - m_ref) <= 0.006,
          f"overlap {r.overlap:.4f} vs {m_ref}, run {took:.1f} s")
    check(f"8 exact_mixture False against True, {T} K",
          abs(r.overlap - e.overlap) <= 0.01 and abs(r.photons - e.photons) <= 1e-9,
          f"overlap {r.overlap:.4f} vs {e.overlap:.4f}, photons {r.photons:.5f} vs {e.photons:.5f}")
r, took = cycle("no overlap", 15, 77, 3, 45.0, want_overlap=False)
check("8 without two-time function: same photons, overlap NaN, under 1 s",
      np.isnan(r.overlap) and abs(r.photons - FAST[77].photons) <= 1e-9 and took < 1.0, f"run {took:.2f} s")

# the reduction of the bath in the two-time function, against a far tighter cut
keep = osm._HSV_TOL
osm._HSV_TOL = 1e-10
tight = [cycle("tight exact", 15, 77, 3, 45.0, exact_mixture=True)[0], cycle("tight single", 15, 77, 3, 45.0)[0]]
osm._HSV_TOL = keep
diffs = [EXACT[15, 77].overlap - tight[0].overlap, FAST[77].overlap - tight[1].overlap]
check("reduced bath against a far tighter cut: overlap within 2e-4", max(map(abs, diffs)) <= 2e-4,
      f"differences {diffs[0]:+.1e} (mixture), {diffs[1]:+.1e} (single start)")

# ------------------------------------------------------------------ 11. slower refill, values of an independent script
for T, refill, m_ref, n_ref in ((77, 20.0, 0.977, 0.727), (77, 50.0, 0.960, 0.586), (150, 20.0, 0.977, 0.673),
                                (150, 50.0, 0.959, 0.554)):
    r, took = cycle(f"11 {T} {refill:g}", 15, T, 3, 45.0, refill_ps=refill)
    check(f"11 refill {refill:g} ps, 15 x 5 nm, {T} K", abs(r.overlap - m_ref) <= 0.006 and
          abs(r.photons - n_ref) <= 0.012, f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}")

# ------------------------------------------------------------------ 9. one fast start against oneway_cavity.run
_, _, pair, rates, _, _ = setup(15, 77)
level = 60.0                                            # downhill: the hop back is slower by exp(-level / k_B T)
h_in = 5.0
fast_pair = replace(pair, tunnel_meV=float(np.sqrt(h_in / (2.0 * rates.rate(level)))))
one = osm.Clock((level,), hold_ps=45.0, off_meV=level)
r = osm.run_source(dot_bath(15, 77), fast_pair, rates, one, CAVITY, p_electrons=[0.0, 0.0, 1.0],
                   p_holes=[0.0] * 6 + [1.0])
BUDGET.append(("9", r.photons + r.lost_inside + r.lost_electron + r.not_injected + r.left_at_end - r.p_loaded))
ref = ow.run(dot_bath(15, 77), replace(CAVITY, tau_load_ps=1.0 / h_in, shift_meV=one.shift_meV, shift_at_ps=45.0,
                                       shift_ps=one.shift_ps, open_at_ps=45.0 + one.open_delay_ps,
                                       open_rise_ps=one.open_rise_ps),
             ow.Refill(time_ps=5.0, gap_meV=pair.hole_gap_meV))
check("9 one fast start agrees with oneway_cavity.run", len(r.starts) == 1 and abs(r.photons - ref.photons) <= 0.02,
      f"photons {r.photons:.4f} vs {ref.photons:.4f}, overlap {r.overlap:.4f} vs {ref.overlap:.4f}")

# ------------------------------------------------------------------ 7. budget
worst = max(BUDGET, key=lambda x: abs(x[1]))
check("7 photons + lost_inside + lost_electron + not_injected + left = p_loaded in every run", abs(worst[1]) <= 2e-3,
      f"{len(BUDGET)} runs, worst {worst[1]:+.1e} ({worst[0]})")

# ------------------------------------------------------------------ 10. errors
_, _, pair, rates, p_e, p_h = setup(15, 77)
ok_clock = osm.Clock((0.0,))
nobath = sc.bath(None, 77.0)
unlocked = replace(pair, V_eh_meV=pair.V_eh_meV + 100.0)


def source(p=pair, c=ok_clock, cav=CAVITY, **kw):
    return osm.run_source(nobath, p, rates, c, cav, p_electrons=p_e, p_holes=p_h, **kw)


BAD = []
for value in (0.0, -1.0, np.nan):
    c = osm.Clock((0.0,), hold_ps=value)
    BAD += [("hold_ps", lambda c=c: osm.count(pair, rates, c, p_e, p_h)), ("hold_ps", lambda c=c: source(c=c))]
BAD += [("levels_meV", lambda: osm.count(pair, rates, osm.Clock(()), p_e, p_h)),
        ("levels_meV", lambda: source(c=osm.Clock(()))),
        ("width_ueV", lambda: osm.hop_rates(None, 77.0, -1.0)),
        ("extra_width_meV", lambda: osm.hop_rates(None, 77.0, 1.0, extra_width_meV=-0.1)),
        ("lock", lambda: osm.staircase(unlocked)),
        ("lock", lambda: osm.count(unlocked, rates, ok_clock, p_e, p_h)),
        ("lock", lambda: source(unlocked)),
        ("shift_at_ps", lambda: source(cav=replace(CAVITY, shift_at_ps=10.0))),
        ("tau_load_ps", lambda: source(cav=replace(CAVITY, tau_load_ps=1.0))),
        ("open_at_ps", lambda: source(cav=replace(CAVITY, open_at_ps=None))),
        ("refill_ps", lambda: source(refill_ps=0.0)),
        ("weight_min", lambda: source(weight_min=2.0)),
        ("steps", lambda: osm.staircase(pair, 2)),
        ("T_K", lambda: osm.shell_numbers(20.0, 40.0, 0.0, 2)),
        ("photon_ps", lambda: osm.count(pair, rates, ok_clock, p_e, p_h, photon_ps=0.0))]
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("10 every bad input raises ValueError naming it", not missed,
      f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

# ------------------------------------------------------------------ 12. LO phonons of the hop
def sized(d, h, T):
    """(phonons, width, pair with tunnel 0.2 meV, charge width) of a d x h nm dot of the InGaAsP/InP card."""
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": float(h)}, float(T))
    pair = replace(osm.dot_pair(em.solved.energies, h, barrier_nm=7.0), tunnel_meV=0.2)
    width = em.gamma_star_ns * sc.HBAR / 1000.0
    return em.phonon, width, pair, osm.lateral_width_nm(pair.U_ee_meV, h)


for d, h, refs, share_ref in ((15, 5.0, (0.010, 0.016, 0.065), 0.33), (13, 5.0, (0.011, 0.018, 0.075), 0.32),
                              (10, 7.0, (0.017, 0.028, 0.096), 0.37)):
    _, _, pair, length = sized(d, h, 77)
    energy, share = osm.field_energy(length, h, float(d))
    want = pair.U_ee_meV - pair.V_ee_meV
    check(f"12 field energy = U_ee - V_ee, {d} x {h:g} nm", abs(energy / want - 1.0) <= 0.02,
          f"{energy:.2f} vs {want:.2f} meV")
    S = [m.huang_rhys for m in osm.lo_modes(length, h, float(d))]
    check(f"12 Huang-Rhys factors and share inside, {d} x {h:g} nm",
          all(abs(a - r) <= max(0.05 * r, 0.001) for a, r in zip(S, refs)) and abs(share - share_ref) <= 0.01,
          f"S {np.round(S, 4)} vs {refs}, share {share:.3f} vs {share_ref}")

# one very long-lived mode against the Huang-Rhys series
ph, width, _, _ = sized(15, 5.0, 150)
S, hw = 0.1, 43.0
plain = osm.hop_rates(ph, 150.0, width)
dressed = osm.hop_rates(ph, 150.0, width, lo_modes=(osm.LOMode(hw, S, 1e6),))
n = 1.0 / np.expm1(hw / (osm.KB_MEV * 150.0))
x = np.arange(-60.0, 60.01, 0.25)
series = sum(np.exp(-S * (2 * n + 1)) * ((n + 1) / n) ** (p / 2.0) * iv(p, 2 * S * np.sqrt(n * (n + 1)))
             * plain.rate(x - p * hw) for p in range(-8, 9))
worst = float(np.abs(dressed.rate(x) - series).max() / plain.rate(0.0))
check("12 one long-lived mode: R(E) = sum_p W_p R0(E - p hw)", worst <= 1e-3, f"worst {worst:.1e} of R0(0)")

for T in (77, 150, 300):
    ph, width, _, length = sized(15, 5.0, T)
    r = osm.hop_rates(ph, T, width, lo_modes=osm.lo_modes(length, 5.0, 15.0))
    total = np.trapezoid(r.r, r.x_meV) / (2.0 * np.pi / osm.HBAR_MEV)
    db = [sc.KB / 1000.0 * T * np.log(r.rate(x) / r.rate(-x)) for x in (10.0, 30.0)]
    check(f"12 sum rule and detailed balance with LO modes, {T} K",
          abs(total - 1.0) <= 0.01 and abs(db[0] - 10.0) <= 0.3 and abs(db[1] - 30.0) <= 0.3,
          f"{total:.5f}, {db[0]:.3f} and {db[1]:.3f} meV")

for d, h, T, p1, g2 in ((15, 5.0, 150, 0.956, 0.0054), (13, 5.0, 150, 0.966, 0.0256), (10, 7.0, 300, 0.840, 0.084)):
    ph, width, pair, length = sized(d, h, T)
    rates = osm.hop_rates(ph, T, width, lo_modes=osm.lo_modes(length, h, float(d)))
    p_e = osm.shell_numbers(pair.U_inj_meV, pair.inj_gap_meV, T, 2)
    p_h = osm.shell_numbers(pair.U_hh_meV, pair.hole_gap_meV, T, 6)
    r = osm.count(pair, rates, clock_for(pair, 3, 45.0), p_e, p_h)
    check(f"12 counting with LO phonons, {d} x {h:g} nm, {T} K, 3 x 45 ps",
          abs(r.p1 - p1) <= 0.005 and abs(r.g2 - g2) <= 0.1 * g2,
          f"p1 {r.p1:.4f} vs {p1}, g2 {r.g2:.5f} vs {g2}")

# values recorded from oneway_source.py before extra_density and lo_modes were added
ph, width, _, _ = sized(15, 5.0, 150)
ok = True
for args, ref in (((None, 77.0, 20.0), (6.978960860781608e-06, 10.362623620357454, 0.029019923155774348,
                                        4840.531624779234)),
                  ((ph, 150.0, width), (5.175309263711307e-05, 2.7388251386613884, 0.09698078648403298,
                                        4840.528587106752))):
    for kw in ({}, {"lo_modes": None}):
        r = osm.hop_rates(*args, **kw)
        got = (r.rate(-24.0), r.rate(0.0), r.rate(5.0), float(r.r.sum()))
        ok = ok and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(got, ref))   # numpy versions
check("12 lo_modes=None matches the version before to 1e-9", ok)

# ------------------------------------------------------------------ 13. one electron in the injector
ph, width, pair, length = sized(13, 5.0, 150)
drain = osm.hop_rates(ph, 150, width, lo_modes=osm.lo_modes(length, 5.0, 13.0))
p_h = osm.shell_numbers(pair.U_hh_meV, pair.hole_gap_meV, 150, 6)
for residue in (1e-9, 3e-3, 0.5):
    p, ratio = osm.emptied_injector(pair, drain, residue)
    check(f"13 emptied injector, residue {residue:g}: p2 = residue, sum 1",
          p[2] == residue and abs(p.sum() - 1.0) <= 1e-12 and p.min() >= 0.0 and p.size == osm.shell_numbers(
              pair.U_inj_meV, pair.inj_gap_meV, 150, 2).size and ratio > 1,
          f"p {np.round(p[:3], 5)}, r {ratio:.0f}")
want = 2.0 * drain.rate(0.0) / drain.rate(-pair.U_inj_meV)
check("13 ratio = 2 R(0) / R(-U_inj)", abs(ratio / want - 1.0) <= 1e-12, f"{ratio:.1f}")
step = [a - b for a, b in zip(osm.staircase(pair, 3, electrons=1), osm.staircase(pair, 3))]
check("13 staircase with one electron lies per_electron_meV higher",
      all(abs(x - pair.per_electron_meV) <= 1e-12 for x in step), f"{np.round(step, 6)} vs {pair.per_electron_meV:.6f}")
check("13 staircase default is electrons=2",
      all(osm.staircase(pair, n) == osm.staircase(pair, n, electrons=2) for n in (1, 3, 5))
      and osm.staircase(pair, 3) == (pair.per_hole_meV, 0.0, -pair.per_hole_meV))
r = osm.count(pair, drain, osm.Clock(osm.staircase(pair, 3, electrons=1), hold_ps=70.0), [0.0, 1.0], p_h)
check("13 exactly one electron: p2 = 0", abs(r.p2) <= 1e-12 and r.p1 > 0.5, f"p2 {r.p2:.1e}, p1 {r.p1:.4f}")

flat = osm.HopRates(drain.x_meV, np.where(drain.x_meV < 0, 3.0, 1.0), 150.0)
BAD = [("residue", lambda: osm.emptied_injector(pair, drain, 1e-10)),
       ("residue", lambda: osm.emptied_injector(pair, drain, 0.6)),
       ("rates", lambda: osm.emptied_injector(pair, None)),
       ("U_inj_meV", lambda: osm.emptied_injector(replace(pair, U_inj_meV=0.0, V_ee_meV=0.0), drain)),
       ("ratio", lambda: osm.emptied_injector(pair, flat)),
       ("electrons", lambda: osm.staircase(pair, 3, electrons=3))]
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("13 bad inputs of the emptied injector raise ValueError", not missed,
      f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

# ------------------------------------------------------------------ 14. drain through the band edge of a well
# 13 x 5 nm, LO modes, no layer noise; table of an independent script, AGENT from a physics agent's separate code
EDGES = (8.0, 12.0, 18.0, 22.0)
TABLE = {77: (1976, 4039, 5082, 4874), 150: (249, 323, 345, 311), 230: (79, 104, 110, 95), 300: (43, 58, 62, 52)}
AGENT = {77: 8043, 150: 513, 230: 164, 300: 93}                                 # at edge 18 meV
for T, refs in TABLE.items():
    ph, width, pair, length = sized(13, 5.0, T)
    drain = osm.hop_rates(ph, T, width, lo_modes=osm.lo_modes(length, 5.0, 13.0))
    got = [osm.emptied_injector(pair, drain, edge_meV=e)[1] for e in EDGES]
    check(f"14 drain ratio through a band edge, {T} K, edge 8, 12, 18, 22 meV",
          all(abs(a - r) <= max(0.03 * r, 1.0) for a, r in zip(got, refs)), f"{np.round(got).astype(int)} vs {refs}")
    check(f"14 edge 18 meV within a factor 2 of the physics agent, {T} K",
          AGENT[T] / 2.0 <= got[2] <= 2.0 * AGENT[T], f"{got[2]:.0f} vs {AGENT[T]}")
    p, ratio = osm.emptied_injector(pair, drain, 3e-3, edge_meV=None)
    r = 2.0 * drain.rate(0.0) / drain.rate(-pair.U_inj_meV)
    p1 = r / (r - 1.0) * (3e-3 ** (1.0 / r) - 3e-3)
    q = osm.emptied_injector(pair, drain, 3e-3)
    check(f"14 edge_meV=None is the drain level, {T} K",
          ratio == r and q[1] == r and p[1] == p1 and p[2] == 3e-3 and p[0] == 1.0 - p1 - 3e-3
          and np.array_equal(p, q[0]), f"r {ratio:.6g}")

_, _, pair, _ = sized(13, 5.0, 77)
sharp = osm.hop_rates(None, 77, 300.0, extra_width_meV=0.0, cutoff_meV=1.0)     # a narrow line, no phonons
ratio = osm.emptied_injector(pair, sharp, edge_meV=0.5 * pair.U_inj_meV)[1]
check("14 narrow line without phonons, edge U/2, 77 K: nothing below the edge", ratio > 1e4, f"r {ratio:.3g}")

missed = []
for value in (0.0, -1.0, pair.U_inj_meV, pair.U_inj_meV + 1.0, np.nan):
    try:
        osm.emptied_injector(pair, sharp, edge_meV=value)
        missed.append(f"{value}: no error")
    except ValueError as exc:
        if "edge_meV" not in str(exc):
            missed.append(f"{value}: {exc}")
check("14 bad edge_meV raises ValueError naming it", not missed, "5 cases" + (f", {missed}" if missed else ""))

# ------------------------------------------------------------------ 15. two-way hole contact
# references of an independent generator (opus-check/contactref.py): contact 10 ps, barrier 8 nm, off level -40 meV
ROWS = ((15, 5.0, 77, "two", 0.2, (0.0,), 45.0, 26.35, (.0001, .0688, .9128, .0183, .0000), 0.9903, 0.00170,
         (.004, .958, .037)),
        (13, 5.0, 77, "two", 0.2, (0.0,), 45.0, 32.56, (.0000, .0286, .9657, .0058, .0000), 0.9944, 0.00087,
         (.001, .984, .015)),
        (10, 7.0, 150, "two", 0.2, (0.0,), 60.0, 45.16, (.0004, .1043, .8584, .0368, .0001), 0.9786, 0.01448,
         (.009, .933, .057)),
        (13, 5.0, 150, "one", 0.3, None, 80.0, 32.01, (.0039, .2208, .6570, .1171, .0012), 0.9578, 0.00262,
         (.064, .854, .081)),
        (13, 5.0, 300, "one", 0.4, None, 100.0, 30.70, (.0562, .3300, .2705, .2914, .0487), 0.8761, 0.00539,
         (.169, .565, .226)),
        (13, 5.0, 77, "two", 0.2, tuple(np.linspace(4.0, -4.0, 10)), 10.0, 32.56, (.0000, .0286, .9657, .0058, .0000),
         0.9849, 0.00113, (.001, .984, .015)))


def contact_case(d, h, T, electrons, t, levels, hold):
    em = R.get("material", "ingaasp_inp").build({"diameter_nm": float(d), "height_nm": float(h)}, float(T))
    pair = replace(osm.dot_pair(em.solved.energies, h, barrier_nm=8.0), tunnel_meV=t)
    modes = osm.lo_modes(osm.lateral_width_nm(pair.U_ee_meV, h, 12.5), h, float(d), 8.0)
    rates = osm.hop_rates(em.phonon, T, em.gamma_star_ns * sc.HBAR / 1000.0, lo_modes=modes)
    clock = osm.Clock((pair.per_electron_meV,) if levels is None else levels, hold_ps=hold, off_meV=-40.0)
    p_e = (0.01, 0.987, 0.003) if electrons == "one" else osm.shell_numbers(pair.U_inj_meV, pair.inj_gap_meV, T, 2)
    return pair, rates, clock, p_e


contact = osm.HoleContact(10.0)
for d, h, T, electrons, t, levels, hold, mu, start, p1, g2, shares in ROWS:
    tag = f"{d} x {h:g} nm, {T} K, {electrons}, {1 if levels is None else len(levels)} x {hold:g} ps"
    pair, rates, clock, p_e = contact_case(d, h, T, electrons, t, levels, hold)
    p_h = osm.contact_holes(pair, contact, T, electrons=2)
    got_mu = osm.middle_meV(pair)
    check(f"15 contact start and middle, {tag}", np.abs(p_h[4:9] - start).max() <= 0.002 and abs(got_mu - mu) <= 0.02,
          f"P(4..8) {np.round(p_h[4:9], 4)}, mu {got_mu:.3f} vs {mu}")
    c = osm.count(pair, rates, clock, p_e, p_h, hole_contact=contact)
    _, prob = osm.arrivals(pair, rates, clock, p_e, p_h, hole_contact=contact)
    got = prob.sum(0)[5:8] / prob.sum()
    check(f"15 contact counting, {tag}", abs(c.p1 - p1) <= 0.003 and abs(c.g2 - g2) <= 0.03 * g2
          and np.abs(got - shares).max() <= 0.01,
          f"p1 {c.p1:.4f} vs {p1}, g2 {c.g2:.5f} vs {g2}, photon by 5/6/7 {np.round(got, 3)} vs {shares}")
    check(f"15 arrivals with a contact: total = 1 - p0 less the electrons still in B, {tag}", prob.min() >= -1e-12
          and -1e-9 <= (1.0 - c.p0) - prob.sum() <= 2e-2, f"{prob.sum():.5f} vs 1 - p0 = {1.0 - c.p0:.5f}")

for T in (77, 300):
    pair, rates, clock, _ = contact_case(13, 5.0, T, "two", 0.0, (0.0,), 100.0)
    p_h = osm.contact_holes(pair, contact, T)
    start_ = osm._start([0.0, 0.0, 1.0], p_h, contact)
    end = expm(osm._generator(pair, rates, 0.0, 5.0, None, contact) * 100.0) @ start_.ravel()
    drift = float(np.abs(end.reshape(start_.shape).sum((0, 1, 3)) - start_.sum((0, 1, 3))).max())
    check(f"15 no tunnelling: the hole numbers stay, {T} K", drift <= 1e-9, f"drift {drift:.1e}")

pair, rates, clock, p_e = contact_case(13, 5.0, 150, "one", 0.3, None, 80.0)
p_h = osm.contact_holes(pair, contact, 150)
p_h[[2, 10]] = 0.0
a = osm.count(pair, rates, clock, p_e, p_h)
b = osm.count(pair, rates, clock, p_e, p_h, hole_contact=osm.HoleContact(1e9))
diff = max(abs(a.p0 - b.p0), abs(a.p1 - b.p1), abs(a.p2 - b.p2))
check("15 a contact of 1e9 ps is the frozen hole number", diff <= 1e-6, f"worst {diff:.1e}")

BAD = [("hole_contact_ps", lambda: osm.count(pair, rates, clock, p_e, p_h, hole_contact_ps=10.0,
                                             hole_contact=contact))]
for tau in (0.0, -1.0):
    BAD.append(("tau_ps", lambda tau=tau: osm.count(pair, rates, clock, p_e, p_h, hole_contact=osm.HoleContact(tau))))
for mu in (np.nan, np.inf):
    BAD.append(("fermi_meV", lambda mu=mu: osm.arrivals(pair, rates, clock, p_e, p_h,
                                                        hole_contact=osm.HoleContact(10.0, mu))))
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("15 bad contact inputs raise ValueError", not missed, f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

# ------------------------------------------------------------------ 16. smaller injector dot
en = R.get("material", "ingaasp_inp").build({"diameter_nm": 13.0, "height_nm": 5.0}, 150.0).solved.energies
plain = osm.dot_pair(en, 5.0, barrier_nm=8.0)
for f in (1.1, 0.8):
    got = osm.dot_pair(en, 5.0, barrier_nm=8.0, injector_U_factor=f)
    rise = got.lock_meV - plain.lock_meV
    check(f"16 injector U x {f:g}: lock rises by (f - 1) U_ee, every other field unchanged",
          abs(rise - (f - 1.0) * en["U_ee"]) <= 1e-12 and replace(got, U_inj_meV=plain.U_inj_meV) == plain,
          f"rise {rise:.4f} meV")
check("16 factor 1.0 is the call without it", osm.dot_pair(en, 5.0, barrier_nm=8.0, injector_U_factor=1.0) == plain)
missed = []
for f in (0.0, -1.0, float("nan")):
    try:
        osm.dot_pair(en, 5.0, barrier_nm=8.0, injector_U_factor=f)
        missed.append(f"{f}: no error")
    except ValueError as exc:
        if "injector_U_factor" not in str(exc):
            missed.append(f"{f}: {exc}")
check("16 bad injector_U_factor raises ValueError naming it", not missed, "3 cases" + (f", {missed}" if missed else ""))

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} checks passed in {time.time() - T0:.0f} s")
sys.exit(0 if n_ok == len(RESULTS) else 1)
