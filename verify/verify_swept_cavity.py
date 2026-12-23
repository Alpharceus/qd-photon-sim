"""Checks for the swept-cavity core (fsim_core/swept_cavity.py).

Anchors are numbers the module did not produce: the closed-form bare-dot coherence of the independent-boson
model, qd_gf.zpl_weight, the Landau-Zener probability, the bad-cavity overlap closed form, the incoherent
limit of Grange et al., Phys. Rev. Lett. 114, 193601 (2015), detailed balance with the second-order transfer
rate, and reference values from an independent script.

Run: python verify/verify_swept_cavity.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import qd_gf                                               # noqa: E402
from fsim_core import swept_cavity as sc                                  # noqa: E402
from fsim_core.compose import ensure_loaded                               # noqa: E402
from fsim_core.compose import registry as R                               # noqa: E402

RESULTS = []
T0 = time.time()
HB, KB = sc.HBAR, sc.KB


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "") + f"  [{time.time() - T0:.0f} s]",
          flush=True)


# ------------------------------------------------------------------ fixtures
C_S = 4.6                                              # nm/ps
W = (np.arange(7000) + 0.5) * 14.0 / 7000              # rad/ps
DOTS = dict(large=(0.03, 8.2549, 1.4460), small=(0.05, 3.3019, 0.9038))   # alpha [ps^2], sr, sz [nm]


def density(name):
    alpha, sr, sz = DOTS[name]
    mu, wm = np.polynomial.legendre.leggauss(60)
    x = np.multiply.outer((W / C_S) ** 2, sz**2 * mu**2 + sr**2 * (1.0 - mu**2))
    return alpha * W**3 * (np.exp(-x) @ wm) / 2.0


_BATHS = {}


def dot_bath(name, T, dt=0.2, mem=14.0):
    key = (name, T, dt, mem)
    if key not in _BATHS:
        _BATHS[key] = sc.bath_from_spectral_density(W, density(name), T, dt_ps=dt, memory_ps=mem)
    return _BATHS[key]


# ------------------------------------------------------------------ 1. bare-dot coherence
for name, T, tol, zpl in (("large", 77.0, 1e-3, 0.655), ("small", 77.0, 5e-3, 0.187), ("large", 150.0, 5e-3, None)):
    b = dot_bath(name, T)
    n = np.arange(1, 501)                              # 100 ps
    v, got = b.vl, []
    for _ in n:
        v = b.q[2].T @ v
        got.append(v @ b.vr)
    G = sc.lineshape(W, density(name), T, n * b.dt_ps)[0]
    diff = np.abs(np.array(got) - np.exp(-G))
    # judged over the bath memory, 14 ps; truncation at chi_max makes the error grow beyond it, shown for information
    err = diff[:int(round(14.0 / b.dt_ps))].max()
    check(f"1 bare-dot coherence {name} {T:.0f} K", err < tol,
          f"max error to 14 ps {err:.1e} <= {tol:g}, to 100 ps {diff.max():.1e}, chi {b.info['chi']}")
    if zpl is not None:
        check(f"1 zero-phonon weight {name} {T:.0f} K", abs(b.zpl_weight - zpl) <= 0.002,
              f"{b.zpl_weight:.4f} vs {zpl}")

# ------------------------------------------------------------------ 2. InGaAsP/InP card
ensure_loaded()
for T in (77.0, 150.0):
    ph = R.get("material", "ingaasp_inp").build({}, T).phonon
    b = sc.bath(ph, T)
    ref = qd_gf.zpl_weight(ph, T)
    check(f"2 card zero-phonon weight InGaAsP/InP {T:.0f} K", abs(b.zpl_weight - ref) <= 1e-3,
          f"{b.zpl_weight:.5f} vs qd_gf {ref:.5f}, chi {b.info['chi']}, coherence error {b.info['coherence_error']:.1e}")

# ------------------------------------------------------------------ 3. Landau-Zener
nobath = sc.bath(None, 77.0)
for tr in (100.0, 200.0, 400.0):
    s = sc.Sweep(g_ueV=100.0, kappa_out_ueV=5.0, gamma_loss_ueV=0.0, start_meV=-10.0, end_meV=10.0,
                 t_sweep_ps=tr, hold_ps=0.0)
    r = sc.run(nobath, s, start="exciton")
    lz = 1.0 - np.exp(-2.0 * np.pi * 100.0**2 / (HB * 20000.0 / tr))
    check(f"3 Landau-Zener sweep {tr:.0f} ps", abs(r.photons - lz) <= 0.01 and r.overlap > 0.999,
          f"photons {r.photons:.4f} vs {lz:.4f}, overlap {r.overlap:.5f}")

# ------------------------------------------------------------------ 4. bad cavity, random loading
g, kap, w, tau = 20.0, 800.0, 1.0, 20.0
s = sc.Sweep(g_ueV=g, kappa_out_ueV=kap, gamma_loss_ueV=0.0, width_ueV=w, start_meV=0.0, end_meV=0.0,
             t_sweep_ps=1.0, hold_ps=0.0, tau_load_ps=tau, tail_ps=4000.0)
r = sc.run(nobath, s, start="load")
rate = 4.0 * g**2 / (kap * HB)
ref = rate / (rate + w / HB) * (1.0 / tau) / (1.0 / tau + rate)
check("4 bad-cavity overlap with random loading", abs(r.overlap - ref) <= 0.02, f"{r.overlap:.4f} vs {ref:.4f}")

# ------------------------------------------------------------------ 5. strongly dephased dot
g, w, kap, Gm = 20.0, 2000.0, 1.0, 2.0
s = sc.Sweep(g_ueV=g, kappa_out_ueV=kap, gamma_loss_ueV=Gm, width_ueV=w, start_meV=0.0, end_meV=0.0,
             t_sweep_ps=1.0, hold_ps=0.0, tail_ps=8000.0)
r = sc.run(sc.bath(None, 77.0, dt_ps=0.5), s, start="exciton")
Rr = 4.0 * g**2 / (kap + Gm + w)
n_ref = kap * Rr / (kap * Rr + Gm * (kap + Rr))
m_ref = (Gm + kap * Rr / (kap + Rr)) / (Gm + kap + 2.0 * Rr)
check("5 Grange photons", abs(r.photons - n_ref) <= 0.03, f"{r.photons:.4f} vs {n_ref:.4f}")
check("5 Grange overlap", abs(r.overlap - m_ref) <= 0.03, f"{r.overlap:.4f} vs {m_ref:.4f}")

# ------------------------------------------------------------------ 6. phonon-assisted transfer
b = dot_bath("large", 77.0)
J = density("large")
dw = 14.0 / 7000
f = J / W**2 * dw
coth = 1.0 / np.tanh(HB * W / (2.0 * KB * 77.0))
tc = np.arange(0.0, 60.0 + 1e-9, 0.02)                 # correlation function of the relaxed exciton
phi = np.concatenate([np.cos(np.multiply.outer(t, W)) @ (f * coth) - 1j * (np.sin(np.multiply.outer(t, W)) @ f)
                      for t in np.array_split(tc, 30)])
S = (f * coth).sum()
corr = np.exp(phi - S) - np.exp(-S)                    # the constant zero-phonon part has no real transform
for D in (1.0, 2.0):
    rates = []
    for start in ("exciton", "photon"):
        s = sc.Sweep(g_ueV=10.0, kappa_out_ueV=0.0, gamma_loss_ueV=0.0, start_meV=D, end_meV=D, t_sweep_ps=1.0,
                     hold_ps=0.0, tail_ps=119.0)
        r = sc.run(b, s, start=start, want_overlap=False)
        p = r.p_cavity if start == "exciton" else r.p_exciton
        sel = r.t_ps >= 8.0
        wt = r.t_ps[sel] * D * 1000.0 / HB
        basis = np.stack([np.ones(sel.sum()), r.t_ps[sel], np.cos(wt), np.sin(wt)], 1)
        rates.append(np.linalg.lstsq(basis, p[sel], rcond=None)[0][1])
    ratio, want = rates[0] / rates[1], np.exp(D * 1000.0 / (KB * 77.0))
    check(f"6 detailed balance D = +{D:g} meV", abs(ratio / want - 1.0) <= 0.05, f"ratio {ratio:.4f} vs {want:.4f}")
    ref = 2.0 * (10.0 / HB) ** 2 * np.trapezoid(np.exp(1j * D * 1000.0 / HB * tc) * corr, tc).real
    check(f"6 exciton-to-photon rate D = +{D:g} meV", abs(rates[0] / ref - 1.0) <= 0.05,
          f"{rates[0]:.4e} vs {ref:.4e} per ps")

# ------------------------------------------------------------------ 7. independent reference values
BASE = sc.Sweep(g_ueV=289.0, kappa_out_ueV=18.7, width_ueV=62.9, start_meV=-7.6, end_meV=5.2, t_sweep_ps=36.0)
FIRST = replace(BASE, hold_ps=10.0)
SECOND = replace(BASE, tau_load_ps=20.0, hold_ps=100.0)
THIRD = replace(BASE, tau_load_ps=5.0, hold_ps=25.0)
CASES = (("exciton at t = 0, 10 ps hold", FIRST, "exciton", 0.8548, 0.7330),
         ("loading 20 ps, hold 100 ps", SECOND, "load", 0.8261, 0.6919),
         ("loading 5 ps, hold 25 ps", THIRD, "load", 0.8503, 0.7259),
         ("loading 5 ps, kappa_int = 1", replace(THIRD, kappa_int_ueV=1.0), "load", 0.8468, 0.6905),
         ("exciton at t = 0, w = 0", replace(FIRST, width_ueV=0.0), "exciton", 0.9514, 0.7533))
RUNS = []
for name, s, start, m_ref, n_ref in CASES:
    t = time.time()
    r = sc.run(b, s, start=start)
    RUNS.append(r)
    check(f"7 reference: {name}", abs(r.overlap - m_ref) <= 0.006 and abs(r.photons - n_ref) <= 0.006,
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}, run {time.time() - t:.1f} s, "
          f"chi {b.info['chi']}")

# ------------------------------------------------------------------ 8. convergence
base = RUNS[0]
for label, other in (("dt 0.4 ps", dot_bath("large", 77.0, dt=0.4)), ("memory 10 ps", dot_bath("large", 77.0, mem=10.0))):
    r = sc.run(other, FIRST, start="exciton")
    dm, dn = r.overlap - base.overlap, r.photons - base.photons
    check(f"8 convergence: {label}", abs(dm) <= 0.005 and abs(dn) <= 0.005, f"d overlap {dm:+.4f}, d photons {dn:+.4f}")

# ------------------------------------------------------------------ 9. gate and clocked output
static = RUNS[1]
r = sc.run(b, replace(SECOND, gate_ps=1e6), start="load")
check("9 gate covering everything", abs(r.overlap - static.overlap) <= 1e-6 and abs(r.photons - static.photons) <= 1e-6,
      f"d overlap {r.overlap - static.overlap:.1e}, d photons {r.photons - static.photons:.1e}")
clocked = sc.run(b, replace(SECOND, open_at_ps=SECOND.t_sweep_ps), start="load")
check("9 clocked output raises the overlap", clocked.overlap > static.overlap,
      f"{clocked.overlap:.4f} vs static {static.overlap:.4f}, photons {clocked.photons:.4f} vs {static.photons:.4f}")
gated = sc.run(b, replace(SECOND, gate_start_ps=20.0, gate_ps=100.0), start="load")
parts = gated.photons_before_gate + gated.photons + gated.photons_after_gate
ok = (gated.photons <= gated.photons_total + 1e-12 and clocked.photons <= clocked.photons_total + 1e-12
      and gated.photons <= static.photons_total + 1e-12 and clocked.photons <= static.photons_total + 1e-12
      and abs(parts - gated.photons_total) <= 1e-9)
check("9 gate and clocked output never exceed photons_total", ok,
      f"gated {gated.photons:.4f}, clocked {clocked.photons:.4f}, static total {static.photons_total:.4f}")

# ------------------------------------------------------------------ 10. jitter
vals = [sc.jitter_factor(18.7, x) for x in (0.0, 1.0, 3.0, 10.0, 30.0)]
ref = sc.jitter_factor(18.7, 0.1 * HB / 18.7)
check("10 jitter factor", vals[0] == 1.0 and all(a > c for a, c in zip(vals, vals[1:])) and abs(ref - 0.8965) <= 1e-3,
      f"at kappa sigma/hbar = 0.1: {ref:.5f}")

# ------------------------------------------------------------------ 11. errors
OK = sc.Sweep(g_ueV=100.0, kappa_out_ueV=20.0, hold_ps=1.0, t_sweep_ps=2.0, tail_ps=1.0)
BAD = []
for field in ("g_ueV", "kappa_out_ueV", "kappa_int_ueV", "gamma_loss_ueV", "width_ueV", "t_sweep_ps", "hold_ps",
              "tau_load_ps", "open_at_ps", "gate_start_ps", "gate_ps", "tail_ps"):
    for value in (-1.0, np.nan, np.inf):
        BAD.append((field, lambda f=field, v=value: sc.run(nobath, replace(OK, **{f: v}))))
for field in ("start_meV", "end_meV"):
    BAD.append((field, lambda f=field: sc.run(nobath, replace(OK, **{f: np.nan}))))
BAD += [("shape", lambda: sc.run(nobath, replace(OK, shape="step"))),
        ("start", lambda: sc.run(nobath, OK, start="vacuum")),
        ("gate_ps", lambda: sc.run(nobath, replace(OK, gate_ps=0.0))),
        ("T_K", lambda: sc.bath(None, 0.0)),
        ("T_K", lambda: sc.bath(None, -1.0)),
        ("T_K", lambda: sc.bath_from_spectral_density(W, density("large"), np.nan)),
        ("T_K", lambda: sc.lineshape(W, density("large"), 0.0, [0.0])),
        ("dt_ps", lambda: sc.bath(None, 77.0, dt_ps=0.0)),
        ("dt_ps", lambda: sc.bath_from_spectral_density(W, density("large"), 77.0, dt_ps=-0.2)),
        ("memory_ps", lambda: sc.bath(None, 77.0, memory_ps=-1.0)),
        ("omega", lambda: sc.bath_from_spectral_density(-W, density("large"), 77.0)),
        ("J", lambda: sc.bath_from_spectral_density(W, -density("large"), 77.0)),
        ("kappa_ueV", lambda: sc.jitter_factor(-1.0, 1.0)),
        ("sigma_ps", lambda: sc.jitter_factor(1.0, np.nan)),
        ("p_one", lambda: sc.two_photon_g2(-0.1, 0.1, 0.5)),
        ("p_two", lambda: sc.two_photon_g2(0.1, np.inf, 0.5)),
        ("photons_per_pair", lambda: sc.two_photon_g2(0.1, 0.1, -0.5))]
missed = []
for name, call in BAD:
    try:
        call()
        missed.append(f"{name}: no error")
    except ValueError as exc:
        if name not in str(exc):
            missed.append(f"{name}: {exc}")
check("11 every bad input raises ValueError naming it", not missed, f"{len(BAD)} cases" + (f", {missed}" if missed else ""))

# ------------------------------------------------------------------ 12. counting window
for tail, m_ref, n_ref in ((300.0, 0.8566, 0.6794), (1000.0, 0.7766, 0.7136)):
    r = sc.run(b, replace(SECOND, tail_ps=tail), start="load")
    noted = any("counted_until_ps" in n for n in r.notes)
    check(f"12 tail {tail:.0f} ps", abs(r.overlap - m_ref) <= 0.006 and abs(r.photons - n_ref) <= 0.006
          and abs(r.counted_until_ps - (SECOND.t_sweep_ps + tail)) <= 1e-9 and noted == (r.p_exciton_end_of_run > 0.01),
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}, "
          f"exciton left {r.p_exciton_end_of_run:.4f}, note {noted}")
    if tail == 300.0:
        short = r
window = SECOND.t_sweep_ps + 300.0
r = sc.run(b, replace(SECOND, gate_ps=window), start="load")
check("12 explicit gate equals the 300 ps tail",
      abs(r.overlap - short.overlap) <= 1e-6 and abs(r.photons - short.photons) <= 1e-6
      and abs(r.counted_until_ps - window) <= 1e-9,
      f"d overlap {r.overlap - short.overlap:.1e}, d photons {r.photons - short.photons:.1e}")

# ------------------------------------------------------------------ 13. store and release against another method
# Reference: hierarchical equations of motion (bath fitted by exponentials, no time slicing, no matrix products),
# written separately. Closed cavity, output opened at the end of the ramp, 41 ps window.
STORE = sc.Sweep(g_ueV=289.0, kappa_out_ueV=83.1, kappa_int_ueV=1.0, start_meV=-13.8, end_meV=13.8, t_sweep_ps=68.0,
                 tau_load_ps=20.0, hold_ps=80.0, open_at_ps=68.0, gate_start_ps=68.0, gate_ps=41.0)
for name, T, w, m_ref, n_ref in (("large", 77.0, 62.9, 0.998, 0.602), ("large", 150.0, 667.0, 0.976, 0.454),
                                 ("small", 77.0, 62.9, 0.994, 0.475)):
    r = sc.run(dot_bath(name, T), replace(STORE, width_ueV=w), start="load")
    check(f"13 store and release {name} {T:.0f} K", abs(r.overlap - m_ref) <= 0.006 and abs(r.photons - n_ref) <= 0.006,
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}")

# ------------------------------------------------------------------ 14. store and release with the linewidth bath
# Same sweep as check 13, with the zero-phonon width in the bath (sweep width 0). Reference values from HEOM.
W_LONG = (np.arange(22500) + 0.5) * 90.0 / 22500       # rad/ps, long enough for the Drude tail


def density_long(name):
    alpha, sr, sz = DOTS[name]
    mu, wm = np.polynomial.legendre.leggauss(60)
    x = np.multiply.outer((W_LONG / C_S) ** 2, sz**2 * mu**2 + sr**2 * (1.0 - mu**2))
    return alpha * W_LONG**3 * (np.exp(-x) @ wm) / 2.0


for T, w, m_ref, n_ref in ((77.0, 62.91, 0.999, 0.615), (150.0, 667.3, 0.997, 0.475)):
    J = density_long("large") + sc.linewidth_spectral_density(W_LONG, T, w, cutoff_meV=2.0)
    r = sc.run(sc.bath_from_spectral_density(W_LONG, J, T, dt_ps=0.1, memory_ps=14.0), replace(STORE, width_ueV=0.0),
               start="load")
    check(f"14 store and release with linewidth bath, large {T:.0f} K",
          abs(r.overlap - m_ref) <= 0.006 and abs(r.photons - n_ref) <= 0.006,
          f"overlap {r.overlap:.4f} vs {m_ref}, photons {r.photons:.4f} vs {n_ref}")

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} checks passed in {time.time() - T0:.0f} s")
sys.exit(0 if n_ok == len(RESULTS) else 1)
