"""Checks of fsim_core/turnstile.py against numbers it did not produce: the
grand-canonical distribution, closed forms, an independently written counting
code (verify/data/turnstile_anchors.json) and the 1998 turnstile benchmark
(Yamamoto, Kim, Benson, Kan, 6th Int. Symp. Nanostructures: Physics and
Technology, St Petersburg 1998, pp. 518-523).

Run: OMP_NUM_THREADS=2 python verify/verify_turnstile.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from math import comb

import numpy as np
from scipy.linalg import expm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fsim_core import turnstile as ts  # noqa: E402

KB = 0.0861733262
HBAR = 6.582119569e-4
# The GaN/AlN anchors (verify/data/turnstile_anchors.json) and the checks below were computed with the preset as it
# stood before the 2026-12-22 nitride turnstile revision, so that pre-revision preset is frozen here.
GAN_ALN_PRE_REVISION = ts.DotParams(
    U_ee=63.0, U_hh=95.0, U_eh=75.0, kappa=0.625, D_e=42.0, D_h=17.0, B_e=1000.0, B_h=500.0, nu=1000.0, Gamma_r=1.0,
    k_rel=200.0, gamma_sf=0.01, d_bd=1.0, line_offsets={"X": 0.0, "X-": -12.0, "X+": 20.0, "XX": -34.0, "M": -34.0},
    name="GaN/AlN")
DOTS = {"InAs/GaAs": ts.INAS_GAAS, "GaN/AlN": GAN_ALN_PRE_REVISION}
PASSED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    PASSED.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def steady(L):
    A = L.copy()
    A[-1, :] = 1.0
    rhs = np.zeros(len(L))
    rhs[-1] = 1.0
    return np.linalg.solve(A, rhs)


def turnstile_row(a, res_kw=None, **kw):
    dot = DOTS[a["material"]]
    T = a["T_K"]
    phases = ts.seed_and_hold(dot, T, a["x_seed"], a["x_hold"], a["y_hold"], *a["phases_ns"])
    res = ts.Reservoirs(a["G_e"], a["G_h"], **(res_kw or {}))
    return ts.turnstile_cycle(dot, res, phases, T, ts.linewidth_meV(dot.name, T), cap_p=a["cap_p"],
                              filter_scale=a["filter_scale"], **kw)


def compare(r, a):
    errs = [abs(r[k] / a[j] - 1.0) for k, j in
            (("g2_filtered", "g2f"), ("g2_all", "g2all"), ("n_emitted", "NX"), ("n_detected", "det"))]
    return max(errs)


# 1 ------------------------------------------------------------------- Gibbs
def check_gibbs():
    x, y = 20.0, -30.0
    for dot in DOTS.values():
        for T in (4.0, 77.0, 300.0):
            L, _, states = ts.generator(replace(dot, Gamma_r=0.0), ts.Reservoirs(2.0, 20.0), T, x, y)
            logw = []
            for es, ep, hs, hp, tag in states:
                k = dot.kappa
                E = (dot.D_e * ep + dot.D_h * hp
                     + dot.U_ee * (comb(es, 2) + k * (es * ep + comb(ep, 2)))
                     + dot.U_hh * (comb(hs, 2) + k * (hs * hp + comb(hp, 2)))
                     - dot.U_eh * (es * hs + k * (es * hp + ep * hs + ep * hp))
                     - (dot.d_bd if tag == "D" else 0.0))
                g = 2 if tag else comb(2, es) * comb(4, ep) * comb(2, hs) * comb(4, hp)
                logw.append(math.log(g) - (E - x * (es + ep) - y * (hs + hp)) / (KB * T))
            w = np.exp(np.array(logw) - max(logw))
            dev = np.abs(steady(L) - w / w.sum()).max()
            check(f"1. Gibbs {dot.name} {T:.0f} K", dev < 1e-12 and len(states) == 82, f"max dev {dev:.1e}")


# 2 ----------------------------------------------------------------- plateau
def check_plateau():
    dot = replace(ts.INAS_GAAS, Gamma_r=0.0, D_e=1e4, D_h=1e4, B_e=1e5, B_h=1e5)
    for T, ref in ((30.0, "3.253e-03"), (77.0, "9.705e-02"), (300.0, "3.607e-01")):
        L, _, states = ts.generator(dot, ts.Reservoirs(2.0, 20.0), T, dot.U_ee / 2, -1e3)
        p = steady(L)
        err = 1.0 - sum(p[i] for i, s in enumerate(states) if s[0] + s[1] == 1 and s[2] + s[3] == 0)
        check(f"2. plateau-centre P(n != 1) at {T:.0f} K", f"{err:.3e}" == ref, f"{err:.4e} vs {ref}")


# 3, 4 ---------------------------------------------------------------- anchors
def check_anchors():
    with open(os.path.join(ROOT, "verify", "data", "turnstile_anchors.json")) as fh:
        data = json.load(fh)
    for a in data["turnstile"]:
        e = compare(turnstile_row(a), a)
        check(f"3. turnstile {a['material']} {a['T_K']} K cap_p={a['cap_p']} filter={a['filter_scale']}",
              e < 0.01, f"max rel err {e:.1e}")
    for a in data["poisson"]:
        dot = DOTS[a["material"]]
        r = ts.poisson_reference(dot, a["T_K"], ts.linewidth_meV(dot.name, a["T_K"]), a["mu"],
                                 a["period_ns"], cap_p=a["cap_p"])
        e = compare(r, a)
        check(f"4. Poisson {a['material']} {a['T_K']} K", e < 0.01, f"max rel err {e:.1e}")
    return data


# 5, 6 -------------------------------------------------------------------- HOM
def check_hom():
    dot = ts.INAS_GAAS
    phases = ts.seed_and_hold(dot, 4.0, 16.758, -18.176, -23.704, 0.4, 3.0, 7.0)
    res = ts.Reservoirs(2.0, 20.0)
    r = ts.turnstile_cycle(dot, res, phases, 4.0, 0.0, hom=True)
    check("5a. HOM InAs 4 K, gamma* = 0", abs(r["hom"] - 0.9312) < 1e-3, f"{r['hom']:.5f}")
    r = ts.turnstile_cycle(replace(dot, gamma_sf=0.0), res, phases, 4.0, 3.0 * HBAR * dot.Gamma_r, hom=True)
    ref = 0.25 * 42.0 / 43.0
    check("5b. HOM seed-and-hold limit, gamma* = 3 Gamma_r", abs(r["hom"] / ref - 1.0) < 0.01,
          f"{r['hom']:.5f} vs {ref:.5f}")
    for width, ref_s in ((3.0, "2.19e-04"), (55.0, "1.20e-05")):
        r = ts.turnstile_cycle(dot, res, phases, 4.0, width, hom=True)
        val = f"{r['hom_dephasing_ceiling']:.2e}"
        check(f"6. dephasing ceiling at {width:.0f} meV", val == ref_s, f"{val} vs {ref_s}")


# 7 ------------------------------------------------------------- generators
def check_generators():
    for dot in DOTS.values():
        for T in (4.0, 300.0):
            for xi in (1.0, 0.05):
                res = ts.Reservoirs(2.0, 20.0, xi=xi)
                L, J, _ = ts.generator(dot, res, T, 20.0, -30.0, E_inj_e=0.0, E_inj_h=-dot.U_eh)
                scale = np.abs(L).max()
                off = L - np.diag(np.diag(L))
                ok = (np.abs(L.sum(axis=0)).max() <= 1e-9 * scale and off.min() >= 0.0
                      and all(j.min() >= 0.0 for j in J.values()))
                phases = ts.seed_and_hold(dot, T, 16.8, -18.2, -23.7, 0.4, 3.0, 7.0)
                phases = tuple(replace(p, E_inj_e=0.0, E_inj_h=-dot.U_eh) for p in phases)
                p = ts.turnstile_cycle(dot, res, phases, T, ts.linewidth_meV(dot.name, T))["p_start"]
                ok = ok and p.min() >= 0.0 and p.max() <= 1.0 and abs(p.sum() - 1.0) < 1e-12
                check(f"7. generator and probabilities {dot.name} {T:.0f} K xi={xi}", ok)


# 8 --------------------------------------------------------------- bias edges
def check_edges(data):
    a = data["turnstile"][0]
    base = turnstile_row(a)
    fast = turnstile_row(a, {"t_rc_ns": 1e-4})
    e = max(abs(fast[k] / base[k] - 1.0) for k in ("g2_filtered", "g2_all", "n_emitted", "n_detected"))
    check("8a. t_rc = 1e-4 ns reproduces t_rc = 0", e < 0.01, f"max rel diff {e:.1e}")
    one = turnstile_row(a, {"t_rc_ns": 0.5})
    two = turnstile_row(a, {"t_rc_ns": 0.5}, edge_refine=2)
    d = abs(two["g2_all"] / one["g2_all"] - 1.0)
    check("8b. doubled edge sub-segments at t_rc = 0.5 ns", d < 0.02,
          f"g2_all {one['g2_all']:.4f} -> {two['g2_all']:.4f}")


# 9 ----------------------------------------------------------- photon balance
def check_balance(data):
    for a in (data["turnstile"][0], data["turnstile"][5]):
        dot = DOTS[a["material"]]
        T = a["T_K"]
        res = ts.Reservoirs(a["G_e"], a["G_h"])
        phases = ts.seed_and_hold(dot, T, a["x_seed"], a["x_hold"], a["y_hold"], *a["phases_ns"])
        segs = []
        for ph in phases:
            L, J, states = ts.generator(dot, res, T, ph.x_meV, ph.y_meV)
            segs.append((L, sum(J.values()), ph.dt_ns))
        n = len(states)
        Phi = np.eye(n)
        for L, _, dt in segs:
            Phi = expm(L * dt) @ Phi
        p = steady(Phi - np.eye(n))
        ne = np.array([s[0] + s[1] for s in states])
        dn = ne[:, None] - ne[None, :]                     # [to, from]
        net = 0.0
        for L, Jsum, dt in segs:
            E = expm(np.block([[L, np.zeros((n, n))], [np.eye(n), np.zeros((n, n))]]) * dt)
            q = E[n:, :n] @ p
            net += float(((dn * (L - Jsum)) @ q).sum())
            p = E[:n, :n] @ p
        photons = sum(turnstile_row(a)["n_by_line"].values())
        check(f"9. photon balance {dot.name} {T} K", abs(photons / net - 1.0) < 1e-6,
              f"photons {photons:.8f}, net electrons {net:.8f}")


# 10 ---------------------------------------------------------- 1998 benchmark
def yamamoto(rate_h_back: float, tau_e=25.0, tau_h=4.0, tau_ph=30.0, period=100.0, duty=0.5) -> float:
    """Photons per cycle of the charging-only turnstile; states empty, one
    electron, electron plus hole. Thermal factors are 0 or 1 (kT << e^2/C)."""
    def gen(e_in, h_in, h_out):
        R = np.zeros((3, 3))
        R[1, 0], R[2, 1], R[1, 2] = e_in, h_in, h_out
        R[0, 2] += 1.0 / tau_ph
        J = np.zeros((3, 3))
        J[0, 2] = 1.0 / tau_ph
        return R - np.diag(R.sum(axis=0)), J

    ops = []
    for (L, J), dt in ((gen(1.0 / tau_e, 0.0, rate_h_back), period * (1 - duty)),
                       (gen(0.0, 1.0 / tau_h, 0.0), period * duty)):
        E = expm(np.block([[L, np.zeros((3, 3))], [J, L]]) * dt)
        ops.append((E[:3, :3], E[3:, :3]))
    p0 = steady(ops[1][0] @ ops[0][0] - np.eye(3))
    return float((ops[0][1] @ p0).sum() + (ops[1][1] @ ops[0][0] @ p0).sum())


def check_yamamoto():
    for back, ref, label in ((0.25, 0.7166, "1/4 per ns"), (0.0, 0.8061, "zero")):
        n = yamamoto(back)
        check(f"10. 1998 turnstile, reverse hole rate {label}", abs(n - ref) < 1e-3, f"{n:.4f} vs {ref}")
    print("      information only: measured first-plateau value 0.81")


# 11 ------------------------------------------------------------- validation
def check_validation():
    dot = ts.INAS_GAAS
    res = ts.Reservoirs(2.0, 20.0)
    ph = (ts.Phase(1.0, 0.0, 0.0),)
    cases = (
        ("T_K", lambda: ts.turnstile_cycle(dot, res, ph, 0.0, 1.0)),
        ("T_K", lambda: ts.generator(dot, res, -1.0, 0.0, 0.0)),
        ("T_K", lambda: ts.poisson_reference(dot, 0.0, 1.0, 0.3, 30.0)),
        ("T_K", lambda: ts.error_budget(dot, res, ph, 0.0)),
        ("dt_ns", lambda: ts.Phase(0.0, 0.0, 0.0)),
        ("Gamma_e", lambda: ts.Reservoirs(-1.0, 1.0)),
        ("Gamma_h", lambda: ts.Reservoirs(1.0, -1.0)),
        ("t_rc_ns", lambda: ts.Reservoirs(1.0, 1.0, t_rc_ns=-1.0)),
        ("Gamma_r", lambda: replace(dot, Gamma_r=-1.0)),
        ("nu", lambda: replace(dot, nu=-1.0)),
        ("xi", lambda: ts.Reservoirs(1.0, 1.0, xi=1.5)),
        ("xi", lambda: ts.Reservoirs(1.0, 1.0, xi=-0.1)),
        ("lever", lambda: ts.two_terminal(0.0, 0.0, 1.0, 1.0, 1.0, 1.0)),
        ("lever", lambda: ts.two_terminal(0.0, 0.0, 1.0, 0.0, 1.0, 1.0)),
        ("target", lambda: ts.turnstile_cycle(dot, res, ph, 4.0, 1.0, target="Y")),
        ("cap_p", lambda: ts.turnstile_cycle(dot, res, ph, 4.0, 1.0, cap_p=0)),
        ("cap_p", lambda: ts.generator(dot, res, 4.0, 0.0, 0.0, cap_p=5)),
    )
    bad = []
    for name, call in cases:
        try:
            call()
            bad.append(f"{name}: no error")
        except ValueError as exc:
            if name not in str(exc):
                bad.append(f"{name}: message {exc}")
    check(f"11. {len(cases)} invalid inputs raise ValueError naming the argument", not bad, "; ".join(bad))


def check_gan_preset():
    g = ts.GAN_ALN
    want = {"U_ee": 100.0, "U_hh": 110.0, "U_eh": 100.0, "kappa": 0.625, "D_e": 200.0, "D_h": 35.0, "B_e": 1000.0,
            "B_h": 500.0, "nu": 1000.0, "Gamma_r": 1.0, "k_rel": 200.0, "gamma_sf": 0.01, "d_bd": 1.0}
    bad = {k: getattr(g, k) for k, v in want.items() if getattr(g, k) != v}
    check("revised GaN/AlN preset values (XX 34 meV below X)",
          not bad and g.line_offsets == {"X": 0.0, "X-": 0.0, "X+": 10.0, "XX": -34.0, "M": -34.0}
          and g.name == "GaN/AlN", str(bad))
    t = g.tags
    check("revised GaN/AlN preset tags: D_e measured range [V], charging energies and D_h unsourced [E], "
          "XX sign depends on the dot",
          t["D_e"].startswith("V:") and "Vardi" in t["D_e"] and "Helman" in t["D_e"]
          and all(t[k].startswith("E: unsourced") for k in ("U_ee", "U_hh", "U_eh", "D_h"))
          and "17 to 100" in t["D_h"] and t["line_offsets"].startswith("V:") and "Kako" in t["line_offsets"])


def main() -> int:
    t0 = time.time()
    check_gibbs()
    check_plateau()
    data = check_anchors()
    check_hom()
    check_generators()
    check_edges(data)
    check_balance(data)
    check_yamamoto()
    check_validation()
    check_gan_preset()
    elapsed = time.time() - t0
    check("12. runtime under 60 s", elapsed < 60.0, f"{elapsed:.1f} s")
    print(f"{sum(PASSED)}/{len(PASSED)} turnstile checks passed")
    return 0 if all(PASSED) else 1


if __name__ == "__main__":
    sys.exit(main())
