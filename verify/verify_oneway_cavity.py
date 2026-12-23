"""Checks for the one-way cavity source core (fsim_core/oneway_cavity.py).

Anchors are numbers the module did not produce: the closed-form coherence of the independent-boson model, values
from hierarchical equations of motion and from an independent process-tensor script, swept_cavity.run for the case
without refill, the Rabi oscillation, the quantum Zeno rate, the lossless plateau of the rate equations and photon
number budgets.

Run: python verify/verify_oneway_cavity.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import oneway_cavity as ow                                    # noqa: E402
from fsim_core import swept_cavity as sc                                     # noqa: E402

RESULTS = []
BUDGET = []                                            # (label, photons + losses + left - 1) of every run
T0 = time.time()
HB, KB = sc.HBAR, sc.KB


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "") + f"  [{time.time() - T0:.0f} s]",
          flush=True)


def run(label, bath, cycle, refill=ow.Refill(), **kw):
    r = ow.run(bath, cycle, refill, **kw)
    BUDGET.append((label, r.photons + r.lost_inside + r.lost_electron + r.left_at_end - 1.0))
    return r


# ------------------------------------------------------------------ fixtures (dots as in verify_swept_cavity)
C_S = 4.6                                              # nm/ps
W = (np.arange(22500) + 0.5) * 90.0 / 22500            # rad/ps, long enough for the Drude tail
DOTS = dict(large=(0.03, 8.2549, 1.4460), small=(0.05, 3.3019, 0.9038))   # alpha [ps^2], sr, sz [nm]
WIDTHS = {77: 62.91, 150: 667.3, 230: 2165.5, 300: 3867.8}                # ueV
MEMORY_PS = 14.0


def density(name):
    alpha, sr, sz = DOTS[name]
    mu, wm = np.polynomial.legendre.leggauss(60)
    x = np.multiply.outer((W / C_S) ** 2, sz**2 * mu**2 + sr**2 * (1.0 - mu**2))
    return alpha * W**3 * (np.exp(-x) @ wm) / 2.0


_BATHS = {}


def dot_bath(name, T, dt=0.2):
    key = (name, T, dt)
    if key not in _BATHS:
        J = density(name) + sc.linewidth_spectral_density(W, T, WIDTHS[T], cutoff_meV=2.0)
        _BATHS[key] = sc.bath_from_spectral_density(W, J, T, dt_ps=dt, memory_ps=MEMORY_PS)
    return _BATHS[key]


def back40(T):
    return float(2.0 * np.exp(-40000.0 / (KB * T)))


# ------------------------------------------------------------------ 1. linewidth bath alone
w, T = WIDTHS[77], 77.0
b = sc.bath(None, T, memory_ps=MEMORY_PS, width_ueV=w)
n = np.arange(1, int(round(MEMORY_PS / b.dt_ps)) + 1)
v, got = b.vl, []
for _ in n:
    v = b.q[2].T @ v
    got.append(v @ b.vr)
got = np.array(got)
G = sc.lineshape(W, sc.linewidth_spectral_density(W, T, w), T, n * b.dt_ps)[0]
err = np.abs(got - np.exp(-G)).max()
late = n * b.dt_ps >= MEMORY_PS / 2.0
rate = -np.polyfit(n[late] * b.dt_ps, np.log(np.abs(got[late])), 1)[0]
check("1 linewidth bath: coherence follows exp(-G)", err <= 1e-3, f"max error {err:.1e}, chi {b.info['chi']}")
check("1 linewidth bath: late decay rate w / 2 hbar", abs(rate / (w / (2.0 * HB)) - 1.0) <= 0.02,
      f"{rate:.5f} vs {w / (2.0 * HB):.5f} per ps")

# ------------------------------------------------------------------ 2. hierarchical equations of motion
# Closed cavity, resonant, loading 5 ps, photon in the mode. Separate HEOM code.
CLOSED = ow.Cycle(g_ueV=289.0, kappa_out_ueV=0.0, shift_meV=0.0, open_at_ps=None, tail_ps=55.0)


def stored(T, g=289.0, refill_ps=5.0, at=(50.0,), tail=55.0, refill=True):
    rf = ow.Refill(time_ps=refill_ps, back_ratio=back40(T)) if refill else None
    r = run(f"2 closed g {g:.0f} {T} K", dot_bath("large", T), replace(CLOSED, g_ueV=g, tail_ps=tail - 45.0), rf,
            want_overlap=False)
    return [float(np.interp(t, r.t_ps, r.p_photon)) for t in at]


for g, refs in ((289.0, (0.926, 0.860, 0.771, 0.716)), (165.0, (0.924, 0.830, 0.686, 0.596))):
    vals = [stored(T, g)[0] for T in (77, 150, 230, 300)]
    check(f"2 HEOM stored photon at 50 ps, g {g:.0f}", all(abs(a - r) <= 0.004 for a, r in zip(vals, refs)),
          "  ".join(f"{a:.4f} vs {r}" for a, r in zip(vals, refs)))
vals = stored(77, refill_ps=20.0, at=(50.0, 100.0), tail=105.0)
check("2 HEOM refill 20 ps, 50 and 100 ps", abs(vals[0] - 0.783) <= 0.004 and abs(vals[1] - 0.831) <= 0.004,
      f"{vals[0]:.4f} vs 0.783, {vals[1]:.4f} vs 0.831")
val = stored(77, refill=False)[0]
check("2 HEOM no refill, 50 ps", abs(val - 0.476) <= 0.004, f"{val:.4f} vs 0.476")

# ------------------------------------------------------------------ 3. independent process-tensor script
# The reference script stops counting 8 hbar / (kappa_out + kappa_int) after its last clock step. The window matters at
# 300 K, where late photons are fed by thermal back-transfer, so it is set explicitly here.
def window(kappa_out, kappa_int=1.0):
    return 8.0 * sc.HBAR / (kappa_out + kappa_int)


PARKED = ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, shift_meV=0.0, open_at_ps=50.0, tail_ps=window(83.0))
DEFAULT = ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, tail_ps=window(83.0))
DEFAULTS_RUNS = {}


def reference(label, name, T, cycle, refill, m_ref, n_ref, dt=0.2):
    t = time.time()
    r = run(f"3 {label} {name} {T} K", dot_bath(name, T, dt), cycle, refill)
    check(f"3 {label} {name} {T} K", abs(r.overlap - m_ref) <= 0.004 and abs(r.photons - n_ref) <= 0.006,
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}, run {time.time() - t:.1f} s, "
          f"chi {dot_bath(name, T, dt).info['chi']}")
    return r


for T, m_ref, n_ref in ((77, 0.970, 0.926), (150, 0.787, 0.927), (300, 0.569, 0.916)):
    reference("parked, opened at 50 ps", "large", T, PARKED, ow.Refill(back_ratio=back40(T)), m_ref, n_ref)
for name, T, m_ref, n_ref in (("large", 77, 0.999, 0.886), ("large", 150, 0.997, 0.832), ("large", 300, 0.990, 0.729),
                              ("small", 77, 0.998, 0.868), ("small", 150, 0.993, 0.765)):
    DEFAULTS_RUNS[name, T] = reference("defaults", name, T, DEFAULT, ow.Refill(), m_ref, n_ref)
reference("defaults, kappa_int 5,", "large", 77, replace(DEFAULT, kappa_int_ueV=5.0, tail_ps=window(83.0, 5.0)), ow.Refill(), 0.999, 0.706)
reference("always open, output 12,", "large", 77, ow.Cycle(g_ueV=289.0, kappa_out_ueV=12.0, shift_meV=0.0,
                                                           open_at_ps=None),
          ow.Refill(back_ratio=back40(77)), 0.706, 0.920)

# ------------------------------------------------------------------ 4. no refill equals swept_cavity
for D in (0.0, 1.0):
    bt = dot_bath("large", 77)
    a = run(f"4 no refill D {D:g}", bt, ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, polarisation_factor=1.0,
                                                 detuning_meV=D, shift_meV=0.0, shift_at_ps=0.0, shift_ps=0.0,
                                                 open_at_ps=None, tail_ps=200.0), None)
    s = sc.run(bt, sc.Sweep(g_ueV=289.0, kappa_out_ueV=83.0, kappa_int_ueV=1.0, start_meV=D, end_meV=D,
                            t_sweep_ps=1.0, hold_ps=0.0, tau_load_ps=5.0, tail_ps=199.0), start="load")
    check(f"4 no refill equals swept_cavity, D = {D:g} meV",
          abs(a.overlap - s.overlap) <= 1e-3 and abs(a.photons - s.photons) <= 1e-3,
          f"overlap {a.overlap:.5f} vs {s.overlap:.5f}, photons {a.photons:.5f} vs {s.photons:.5f}")

# ------------------------------------------------------------------ 6. Rabi oscillation
nobath = sc.bath(None, 77.0)
RABI = ow.Cycle(g_ueV=200.0, kappa_out_ueV=0.0, kappa_int_ueV=0.0, gamma_loss_ueV=0.0, tau_load_ps=0.0,
                shift_meV=0.0, open_at_ps=None, tail_ps=55.0)
r = run("6 Rabi", nobath, RABI, None, want_overlap=False)
want = np.sin(200.0 * 2 ** -0.5 * r.t_ps / HB) ** 2
diff = np.abs(r.p_photon - want).max()
check("6 photon probability follows sin^2(G t / hbar)", diff <= 1e-3, f"max error {diff:.1e}")

# ------------------------------------------------------------------ 7. quantum Zeno
refill = ow.Refill(time_ps=0.02, back_ratio=0.0)
r = run("7 Zeno", nobath, replace(RABI, tail_ps=155.0), refill, want_overlap=False)
sel = r.t_ps >= 1.0
rate = -np.polyfit(r.t_ps[sel], np.log(r.p_electron[sel]), 1)[0]
want = 4.0 * (200.0 * 2 ** -0.5 / HB) ** 2 * refill.time_ps
check("7 Zeno decay rate 4 (G/hbar)^2 / r", abs(rate / want - 1.0) <= 0.03, f"{rate:.5e} vs {want:.5e} per ps")

# ------------------------------------------------------------------ 8. plateau
r = run("8 plateau", dot_bath("large", 77), replace(CLOSED, kappa_int_ueV=0.0, gamma_loss_ueV=0.0, tail_ps=355.0),
        ow.Refill(back_ratio=0.5), want_overlap=False)
check("8 lossless closed cavity reaches (1 + b) / (1 + 2 b)",
      ow.plateau(0.5) == 0.75 and abs(r.p_photon[-1] - 0.75) <= 0.01, f"{r.p_photon[-1]:.4f} vs 0.75")

# ------------------------------------------------------------------ 9. long storage
for tau in (5.0, 20.0):
    r = run(f"9 storage tau {tau:g}", dot_bath("large", 77),
            ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, tau_load_ps=tau, shift_meV=0.0, open_at_ps=250.0),
            ow.Refill(back_ratio=0.0))
    check(f"9 stored photon is indistinguishable, loading {tau:g} ps", r.overlap > 0.995,
          f"overlap {r.overlap:.5f}, photons {r.photons:.4f}")

# ------------------------------------------------------------------ 10. time step
for T in (77, 150):
    fine = run(f"10 dt 0.1 {T} K", dot_bath("large", T, dt=0.1), DEFAULT)
    base = DEFAULTS_RUNS["large", T]
    dm, dn = fine.overlap - base.overlap, fine.photons - base.photons
    check(f"10 dt 0.1 against 0.2 ps, {T} K", abs(dm) < 0.003 and abs(dn) < 0.003,
          f"d overlap {dm:+.4f}, d photons {dn:+.4f}")

# ------------------------------------------------------------------ outputs of a leaking, late-shifting cycle
odd = ow.Cycle(g_ueV=289.0, kappa_out_ueV=83.0, kappa_closed_ueV=2.0, open_at_ps=0.0, open_rise_ps=10.0,
               shift_at_ps=30.0)
r = run("leak, opening at 0, shift after opening", dot_bath("large", 77), odd)
check("leak, opening at t = 0 and a shift after it run",
      np.isfinite(r.overlap) and r.stored_at_open == 0.0 and r.kappa_out_ueV[0] < 83.0 and r.kappa_out_ueV[-1] == 83.0,
      f"overlap {r.overlap:.4f}, photons {r.photons:.4f}")
r = run("always open", dot_bath("large", 77), replace(DEFAULT, open_at_ps=None), want_overlap=False)
check("values at the opening are NaN when always open",
      np.isnan(r.stored_at_open) and np.isnan(r.p_electron_at_open) and np.isnan(r.overlap))
check("state counting of the back ratio",
      all(abs(ow.Refill(carriers=c, gap_meV=0.0).ratio(77.0) - x) <= 1e-12
          for c, x in ((3, 8.0), (4, 3.0), (5, 4.0 / 3.0), (6, 0.5))))

# ------------------------------------------------------------------ 5. budget
worst = max(BUDGET, key=lambda x: abs(x[1]))
check("5 photons + losses + left = 1 in every run", abs(worst[1]) <= 2e-3,
      f"{len(BUDGET)} runs, worst {worst[1]:+.1e} ({worst[0]})")

# ------------------------------------------------------------------ 11. errors
OK = ow.Cycle(g_ueV=100.0, kappa_out_ueV=20.0, shift_at_ps=1.0, shift_ps=1.0, open_at_ps=1.0, tail_ps=1.0)
BAD = []
for field in ("g_ueV", "kappa_out_ueV", "kappa_int_ueV", "kappa_closed_ueV", "gamma_loss_ueV", "polarisation_factor",
              "tau_load_ps", "shift_at_ps", "shift_ps", "open_at_ps", "open_rise_ps", "tail_ps"):
    for value in (-1.0, np.nan, np.inf):
        BAD.append((field, lambda f=field, v=value: ow.run(nobath, replace(OK, **{f: v}))))
for field in ("detuning_meV", "shift_meV"):
    BAD.append((field, lambda f=field: ow.run(nobath, replace(OK, **{f: np.nan}))))
for field, values in (("time_ps", (0.0, -1.0, np.nan)), ("gap_meV", (-1.0, np.inf)), ("carriers", (2, 7, 4.5)),
                      ("back_ratio", (-1.0, np.nan))):
    for value in values:
        BAD.append((field, lambda f=field, v=value: ow.run(nobath, OK, ow.Refill(**{f: v}))))
J0 = sc.linewidth_spectral_density
BAD += [("T_K", lambda: ow.Refill().ratio(0.0)),
        ("bath", lambda: ow.run(None, OK)),
        ("cycle", lambda: ow.run(nobath, None)),
        ("refill", lambda: ow.run(nobath, OK, 5.0)),
        ("tail_ps", lambda: ow.run(nobath, replace(OK, shift_at_ps=0.0, shift_ps=0.0, open_at_ps=None, tail_ps=0.0))),
        ("back_ratio", lambda: ow.plateau(-1.0)),
        ("omega", lambda: J0(-W, 77.0, 1.0)),
        ("T_K", lambda: J0(W, 0.0, 1.0)),
        ("width_ueV", lambda: J0(W, 77.0, -1.0)),
        ("cutoff_meV", lambda: J0(W, 77.0, 1.0, 0.0)),
        ("width_ueV", lambda: sc.bath(None, 77.0, width_ueV=-1.0)),
        ("width_ueV", lambda: sc.bath(None, 77.0, width_ueV=np.nan)),
        ("cutoff_meV", lambda: sc.bath(None, 77.0, width_ueV=1.0, cutoff_meV=0.0))]
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("11 every bad input raises ValueError naming it", not missed,
      f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} checks passed in {time.time() - T0:.0f} s")
sys.exit(0 if n_ok == len(RESULTS) else 1)
