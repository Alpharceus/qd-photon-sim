"""Checks for the clock cycle of the one-way single-photon source (fsim_core/oneway_source.py).

Anchors are numbers the module did not produce: the far-field Coulomb law, tunnel splittings checked against a
finite-difference solution, shell occupations and the pair, counting and whole-cycle values of independent scripts,
detailed balance, the sum rule and the Lorentzian limit of the line shape, oneway_cavity.run for a single fast start,
and probability budgets.

Run: python verify/verify_oneway_source.py   (exit 0 iff all pass)
"""
from __future__ import annotations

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

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} checks passed in {time.time() - T0:.0f} s")
sys.exit(0 if n_ok == len(RESULTS) else 1)
