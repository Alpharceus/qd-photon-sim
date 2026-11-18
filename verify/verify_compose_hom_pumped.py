"""Checks for spec wg-hom-electrical: (A) the pumped-window HOM overlap of incoherent / electrical drives
(lindblad.profile_indistinguishability, used by lindblad_incoherent and jc) and (B) the biexciton radiative rate
Gamma_XX = ratio Gamma0 (F_bg + F_P L_XX) of rates.combine.

Every expected number is computed here from closed forms or an independent brute-force integral; nothing is copied
from the spec's prototype tables. D13 compares with values frozen on the pre-change tree.

Run: python verify/verify_compose_hom_pumped.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import lindblad as lb                                   # noqa: E402
from fsim_core.compose import engine, papers, rates, solvers           # noqa: E402
from fsim_core.compose.types import DrivePlan, EmitterModel, StructureResponse  # noqa: E402
from fsim_core.spectral import cavity_transmission                     # noqa: E402

RESULTS = []
HB = lb.HBAR_MEV_NS
H_UEV = HB * 1e3                     # hbar in ueV ns


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


# ------------------------------------------------------------------ kernel fixtures
def e(i, j, d):
    m = np.zeros((d, d), dtype=complex)
    m[i, j] = 1.0
    return m


def two_level(G, k, gs):
    """(L_tail, D_pump, A, dim) of G <-> X: decay G (+k), dephasing gs, pump D[|X><G|]."""
    c = [math.sqrt(G) * e(0, 1, 2)]
    if k > 0:
        c.append(math.sqrt(k) * e(0, 1, 2))
    if gs > 0:
        c.append(math.sqrt(gs) * e(1, 1, 2))
    return lb.liouvillian(np.zeros((2, 2), dtype=complex), c), lb.dissipator(e(1, 0, 2)), math.sqrt(G) * e(0, 1, 2), 2


def closed_rect(G, k, gs, x):
    """A1.2: single loading uniform on the window, I = [Gt/(Gt + gs)] 2 (x - 1 + e^-x)/x^2, x = Gt tau_on [DR]."""
    Gt = G + k
    return Gt / (Gt + gs) * 2.0 * (x - 1.0 + math.exp(-x)) / x ** 2


SETS = [(1.0, 0.0, 0.0), (1.4, 0.19, 5.0), (14.6, 0.0, 0.98)]


def pumped(G, k, gs, mu, tau):
    L, D, A, d = two_level(G, k, gs)
    I = lb.profile_indistinguishability([(tau, L + (mu / tau) * D)], L, d, A)
    return I, float(lb.indistinguishability(L, d, e(1, 1, d), A))


def main():
    # D1. tau_on -> 0 at fixed mu: the prepared-state overlap
    ok, det = True, []
    for G, k, gs in SETS:
        I, Ip = pumped(G, k, gs, 1.0, 1e-4 / (G + k))
        ok &= rel(I, Ip) < 1e-3
        det.append(f"{I:.6f}/{Ip:.6f}")
    check("D1. tau_on -> 0 (Gamma_t tau_on = 1e-4, mu = 1): I equals the prepared-state overlap to 1e-3 relative", ok, ", ".join(det))

    # D2. reservoir, tau_on -> 0: I = [g_r/(g_r + G)] G/(G + gs)
    G, gs, relax, mu, tau = 1.0, 0.3, 0.2, 0.5, 1e-5
    d3 = 3
    c = [math.sqrt(G) * e(0, 1, d3), math.sqrt(1.0 / relax) * e(1, 2, d3), math.sqrt(gs) * e(1, 1, d3)]
    L3 = lb.liouvillian(np.zeros((d3, d3), dtype=complex), c)
    I3 = lb.profile_indistinguishability([(tau, L3 + (mu / tau) * lb.dissipator(e(2, 0, d3)))], L3, d3, math.sqrt(G) * e(0, 1, d3))
    gr = 1.0 / relax
    want = gr / (gr + G) * G / (G + gs)
    check("D2. reservoir (tau_cap 0.2 ns, mu 0.5, tau_on 1e-5 ns): I = [g_r/(g_r + G)] G/(G + gamma*) to 1e-6 relative",
          rel(I3, want) < 1e-6, f"{I3:.10f} vs {want:.10f}")

    # D3. closed form A1.2 at mu = 1e-4
    ok, worst = True, 0.0
    cases = {}
    for G, k, gs in SETS:
        for x in (0.1, 1.0, 3.0, 10.0):
            I, Ip = pumped(G, k, gs, 1e-4, x / (G + k))
            cases[(G, k, gs, 1e-4, x)] = (I, Ip)
            r = rel(I, closed_rect(G, k, gs, x))
            worst = max(worst, r)
            ok &= r < 5e-4
    check("D3. rectangular window, mu = 1e-4: I = [Gt/(Gt + gamma*)] 2 (x - 1 + e^-x)/x^2 for x in {0.1, 1, 3, 10} (5e-4 relative)",
          ok, f"worst {worst:.2e}")

    # D4. monotone in x at fixed mu; D5. bounds
    ok4, ok5, det = True, True, []
    for mu in (1.0, 1e-4):
        for G, k, gs in SETS:
            vals = []
            for x in (1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0):
                I, Ip = pumped(G, k, gs, mu, x / (G + k))
                cases[(G, k, gs, mu, x)] = (I, Ip)
                vals.append(I)
            ok4 &= all(b < a for a, b in zip(vals, vals[1:]))
            det.append(f"mu {mu:g} G {G:g}: " + " ".join(f"{v:.4f}" for v in vals))
    check("D4. I strictly decreases over Gamma_t tau_on in {1e-3, 1e-2, 0.1, 1, 3, 10} at mu = 1 and mu = 1e-4", ok4, "; ".join(det[:2]))
    for (I, Ip) in cases.values():
        ok5 &= 0.0 < I <= Ip + 1e-9
    check("D5. 0 < I <= I_prepared + 1e-9 in every case of D3 / D4", ok5, f"{len(cases)} cases")

    # D6. independent brute force (uniform grid, explicit expm propagation, 2-D trapezoid, Richardson)
    G, gs, mu, tau = 1.0, 0.3, 1.0, 1.0
    L, D, A, d = two_level(G, 0.0, gs)
    I_new = lb.profile_indistinguishability([(tau, L + mu / tau * D)], L, d, A, tol=1e-9, max_doublings=7)

    def brute(K):
        h = tau / K
        T = tau + 30.0 / G
        n_tot = int(round(T / h))
        U_on, U_off = expm((L + mu / tau * D) * h), expm(L * h)
        steps = [U_on] * K + [U_off] * (n_tot - K)
        a = lb.vec(A.conj())
        b = lb.vec((A.conj().T @ A).T)
        SA = lb.sprepost(A, np.eye(d))
        v = lb.vec(e(0, 0, d))
        rhos = [v]
        for U in steps:
            v = U @ v
            rhos.append(v)
        R = np.array(rhos).T
        npts = R.shape[1]
        w = np.full(npts, h)
        w[0] = w[-1] = 0.5 * h
        N = float(np.real(w @ (b @ R)))
        Gm = np.zeros((npts, npts))
        act = SA @ R
        for j in range(npts):
            if j > 0:
                act[:, :j] = steps[j - 1] @ act[:, :j]
            g = a @ act[:, :j + 1]
            Gm[:j + 1, j] = np.abs(g) ** 2
        Gm = Gm + np.triu(Gm, 1).T
        return float(w @ Gm @ w) / N ** 2

    b1, b2 = brute(32), brute(64)
    b_rich = b2 + (b2 - b1) / 3.0
    check("D6. independent brute-force double integral (uniform grid to tau_on + 30/Gamma, expm steps, Richardson): agreement < 1e-4 "
          "relative (Gamma 1, gamma* 0.3, mu 1, tau_on 1 ns)", rel(I_new, b_rich) < 1e-4, f"{I_new:.8f} vs {b_rich:.8f}")

    # D7. cell splitting
    L, D, A, d = two_level(1.0, 0.0, 0.3)
    tau = 1.0
    Lk = L + 1.0 / tau * D
    one = lb.profile_indistinguishability([(tau, Lk)], L, d, A)
    cuts = np.array([0.03, 0.11, 0.07, 0.29, 0.2, 0.17, 0.13])
    seven = lb.profile_indistinguishability([(float(x) * tau / cuts.sum(), Lk) for x in cuts], L, d, A)
    check("D7. one rectangular cell == the same window as 7 unequal cells (|dI| < 1e-6)", abs(one - seven) < 1e-6,
          f"{one:.9f} vs {seven:.9f}")

    # D8. zero pump in the window, started in |X><X|: the free-decay overlap (three-region assembly)
    ok, det = True, []
    for G, k, gs in SETS:
        L, D, A, d = two_level(G, k, gs)
        I0 = lb.profile_indistinguishability([(0.7 / (G + k), L)], L, d, A, rho0=e(1, 1, d))
        Ir = lb.indistinguishability(L, d, e(1, 1, d), A)
        ok &= abs(I0 - Ir) < 1e-6
        det.append(f"{I0:.8f}/{Ir:.8f}")
    check("D8. zero-pump window started in |X><X| equals lindblad.indistinguishability (1e-6)", ok, ", ".join(det))

    # ---------------------------------------------------------------- engine, electrical / incoherent HOM
    ellis = papers.load_paper(ROOT / "cards" / "papers" / "ellis2008.yaml")

    def ctx_of(dev, solver=None):
        sp = engine._as_spec(dev)
        en = engine._entries(sp)
        vals = engine._central_values(engine._leaves(sp, en))
        return engine._run_point(en, vals, float(vals["T_K"]), solver or sp.solver)

    def ellis_ctx(tau_on, **drive_extra):
        dev = copy.deepcopy(ellis.device)
        dev["drive"]["params"]["tau_on_ns"]["value"] = tau_on
        for kk, vv in drive_extra.items():
            dev["drive"]["params"][kk] = {"value": vv, "unit": "", "tag": "A", "source": "verify_compose_hom_pumped"}
        return ctx_of(dev)

    taus = (0.0002, 0.002, 0.02, 0.2, 1.0, 3.0)
    cs = [ellis_ctx(t) for t in taus]
    homs = [c.d["hom_I"] for c in cs]
    c0 = cs[0]
    check("D9. ellis2008: hom_I strictly decreases over tau_on = 0.0002 ... 3 ns, every run valid, and at 0.0002 ns I_single equals "
          "extra['hom_I_prepared'] to 1e-3 relative",
          all(b < a for a, b in zip(homs, homs[1:])) and all(engine._validity(c)[0] for c in cs)
          and rel(c0.res.I_single, c0.res.extra["hom_I_prepared"]) < 1e-3,
          " ".join(f"{t:g}:{h:.5f}" for t, h in zip(taus, homs)) + f"; prepared {c0.res.extra['hom_I_prepared']:.6f}")
    c_rc = ellis_ctx(0.2, pump_profile="rc")
    c_re = cs[3]
    check("D10. ellis2008 pump_profile rc (default t_rise_ps): hom_I below the rect value at tau_on 0.2 ns and finite",
          math.isfinite(c_rc.d["hom_I"]) and c_rc.d["hom_I"] < c_re.d["hom_I"],
          f"rc {c_rc.d['hom_I']:.6f} < rect {c_re.d['hom_I']:.6f}")

    # D11. registry-default electrical_pulsed (registry defaults of every param; material inas_gaas_sk, structure bulk_planar,
    # setup lens_fibre_det, T 4.2 K: the compose verifiers' default electrical spec)
    dflt = {"schema": "fsim-composed/1", "T_K": 4.2, "material": {"kind": "inas_gaas_sk", "params": {}},
            "structure": {"kind": "bulk_planar", "params": {}}, "drive": {"kind": "electrical_pulsed", "params": {}},
            "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"}
    cd = ctx_of(dflt)
    q2 = float(cd.d["hom_zpl_fraction"]) ** 2
    check("D11. registry-default electrical_pulsed: hom_I < hom_I_prepared x q^2 and hom_V_raw <= hom_I",
          cd.d["hom_I"] < cd.res.extra["hom_I_prepared"] * q2 and cd.d["hom_V_raw"] <= cd.d["hom_I"],
          f"solver {cd.solver.name}, hom_I {cd.d['hom_I']:.5f}, prepared x q^2 {cd.res.extra['hom_I_prepared'] * q2:.5f}, "
          f"hom_V_raw {cd.d['hom_V_raw']:.5f}, g2_0 {cd.d['g2_0']:.5f}")

    # D12. jc vs lindblad_incoherent in the weak-coupling limit g -> 0 (local copy of the verify_compose_engine 18h comparison)
    em = EmitterModel(E_X_meV=1380.0, lambda_nm=900.0, n_host=3.5, gamma0_ns=1.0, k_nr_ns=0.0, gamma_star_ns=0.4, phonon=None,
                      delta_xx_meV=-2.0, gamma_xx_ratio=2.0, fss_ueV=0.0, transitions=frozenset({"X", "XX"}), dipole="in_plane",
                      dEdT_meV_K=0.0, sigma_sd_ueV=0.5, tau_sd_ns=50.0)
    g_ns, k_ns = 0.05, 1000.0          # kappa >> Gamma: the cavity filter delay (O(Gamma/kappa)) is negligible
    sr = StructureResponse(F_P=4 * g_ns ** 2 / (k_ns * em.gamma0_ns), kappa_meV=k_ns * HB, E_mode_meV=em.E_X_meV,
                           g_meV=g_ns * HB, F_bg=1.0, beta0=0.0, eta_out=1.0)
    rt = rates.combine(em, sr, 4.2)
    JC, IL = solvers.JCSolver(), solvers.IncoherentLindbladSolver()
    pair = {}
    for tau_on in (0.05, 1.0):
        pl = DrivePlan("incoherent", "pulsed", 20.0, pump_rate_ns=5.0 if tau_on < 0.1 else 0.25, tau_on_ns=tau_on, relax_ns=0.0)
        pair[tau_on] = (JC.run(pl, em, rt).I_single, IL.run(pl, em, rt).I_single)
    (j1, l1), (j2, l2) = pair[0.05], pair[1.0]
    check("D12. jc and lindblad_incoherent hom (g -> 0) agree within 2 % at tau_on 0.05 ns and 1 ns (mu 0.25), and the 1 ns value is "
          "below the 0.05 ns value in both", rel(j1, l1) < 0.02 and rel(j2, l2) < 0.02 and j2 < j1 and l2 < l1,
          f"0.05 ns jc {j1:.5f} / incoh {l1:.5f}; 1 ns jc {j2:.5f} / incoh {l2:.5f}")

    # D13. coherent paths do not move
    # frozen on the pre-change tree, 2026-11-18
    FROZEN = {
        "somaschi2016": {"hom_I": 0.9236501641462297, "g2_0": 0.0001263640040234966, "B_lens": 0.13052094044087906},
        "uppu2020": {"hom_I": 0.9964080041135706, "g2_0": 0.004797885778785044, "B_lens": 0.7529913352927622},
        "ding2016": {"hom_I": 0.9865834867660473, "g2_0": 0.0021176407794210156, "B_lens": 0.3862698972060353},
        "wang2019b": {"hom_I": 0.9978990966993433, "g2_0": 0.0020711094583584634, "B_lens": 0.5159159188011542},
        "tomm2021": {"hom_I": 0.9610250039831064, "g2_0": 0.010325664130084728, "B_lens": 0.856779306664592},
    }
    ok, det = True, []
    for cid, want in FROZEN.items():
        s = engine.evaluate_spec(copy.deepcopy(papers.load_paper(ROOT / "cards" / "papers" / f"{cid}.yaml").device))["scalars"]
        dev = max(abs(float(s[kk]) - vv) for kk, vv in want.items())
        ok &= dev <= 1e-9
        det.append(f"{cid} {dev:.1e}")
    check("D13. resonant / jc coherent cards (somaschi2016, uppu2020, ding2016, wang2019b, tomm2021): hom_I, g2_0, B_lens equal the "
          "pre-change values to 1e-9", ok, ", ".join(det))

    # ---------------------------------------------------------------- biexciton rule
    def prep(struct, sparams=None, drive="above_band", dparams=None, mat="inas_gaas_sk", mparams=None, T=4.2):
        sp = {"schema": "fsim-composed/1", "T_K": T, "material": {"kind": mat, "params": mparams or {}},
              "structure": {"kind": struct, "params": sparams or {}}, "drive": {"kind": drive, "params": dparams or {}},
              "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"}
        s = engine._as_spec(sp)
        en = engine._entries(s)
        vals = engine._central_values(engine._leaves(s, en))
        em_, _su, sr_, rt_, plan_, _v, _r = engine._prepare(en, vals, T)
        return em_, sr_, rt_, plan_

    def leafv(v, unit="1"):
        return {"value": v, "unit": unit, "tag": "A", "source": "verify_compose_hom_pumped"}

    from fsim_core.compose import structures as _st
    ok, det = True, []
    for struct, sp_ in (("phc_waveguide", None), ("photonic_nanowire", None), ("edge_ridge", None),
                        ("bulk_planar", {"rate_factor": leafv(1.7)})):
        em_d = prep("bulk_planar")[0]
        why = _st.incompatibility(struct, em_d, {})
        if why:
            print(f"      D14: {struct} skipped: the default material is incompatible ({why})")
            continue
        em_, sr_, rt_, _ = prep(struct, sp_)
        ratio = float(em_.gamma_xx_ratio)
        want = (ratio * float(rt_.Gamma0_ns)) * (float(sr_.F_bg) + float(sr_.F_P))
        ok &= (rel(rt_.Gamma_XX_ns, want) < 1e-12 and rt_.L_XX == 1.0 and rel(rt_.Gamma_XX_ns / rt_.Gamma_ns, ratio) < 1e-12
               and sr_.kappa_meV is None)
        det.append(f"{struct} F_bg+F_P {float(sr_.F_bg) + float(sr_.F_P):.4g}")
    check("D14. broadband structures: Gamma_XX = ratio Gamma0 (F_bg + F_P) (1e-12), L_XX = 1, Gamma_XX/Gamma = ratio (1e-12)",
          ok and len(det) >= 3, ", ".join(det))

    r1 = prep("phc_waveguide", {"beta_direct": leafv(0.5)})
    r2 = prep("phc_waveguide", {"beta_direct": leafv(0.9)})
    f1 = float(r1[1].F_bg) + float(r1[1].F_P)
    f2 = float(r2[1].F_bg) + float(r2[1].F_P)
    check("D15. phc_waveguide beta_direct 0.5 vs 0.9: Gamma_XX scales as (F_bg + F_P) (1e-12)",
          f1 != f2 and rel(r2[2].Gamma_XX_ns / r1[2].Gamma_XX_ns, f2 / f1) < 1e-12,
          f"ratio {r2[2].Gamma_XX_ns / r1[2].Gamma_XX_ns:.12f} vs {f2 / f1:.12f}")

    em_b, sr_b, rt_b, _ = prep("bulk_planar", {"rate_factor": leafv(1.0)})
    check("D16. F_bg = 1, F_P = 0 (bulk_planar, rate_factor 1): Gamma_XX_ns == gamma_xx_ratio x Gamma0 bit for bit",
          float(sr_b.F_bg) == 1.0 and float(sr_b.F_P) == 0.0 and rt_b.Gamma_XX_ns == em_b.gamma_xx_ratio * rt_b.Gamma0_ns,
          f"{rt_b.Gamma_XX_ns!r} vs {em_b.gamma_xx_ratio * rt_b.Gamma0_ns!r}")

    # D17. narrow cavity
    em_c, sr_c, rt_c, _ = prep("generic_cavity", {"F_P": leafv(5.0), "kappa_ueV": leafv(150.0, "ueV")})
    ratio = float(em_c.gamma_xx_ratio)
    G0, Fbg, FP = float(rt_c.Gamma0_ns), float(sr_c.F_bg), float(sr_c.F_P)
    k, gs, Gm = float(rt_c.k_nr_ns), float(rt_c.gamma_star_ns), float(rt_c.Gamma_ns)
    kap_u = float(sr_c.kappa_meV) * 1e3

    def lxx(det_u):
        return float(cavity_transmission(det_u, H_UEV * (ratio * (G0 * Fbg + k) + (Gm + k) + gs), kap_u))

    det_xx = float(rt_c.detuning_ueV) + 1e3 * float(em_c.delta_xx_meV)
    want_L = lxx(det_xx)
    ok1 = (rt_c.ph_model is None and rel(rt_c.L_XX, want_L) < 1e-12 and rt_c.L_XX < 0.05
           and ratio * G0 * Fbg <= rt_c.Gamma_XX_ns <= ratio * G0 * Fbg * (1.0 + 0.05 * FP / Fbg))
    Eb_u = -1e3 * float(em_c.delta_xx_meV)
    em_x, sr_x, rt_x, _ = prep("generic_cavity", {"F_P": leafv(5.0), "kappa_ueV": leafv(150.0, "ueV"), "detuning_ueV": leafv(Eb_u, "ueV")})
    G0x, Gmx = float(rt_x.Gamma0_ns), float(rt_x.Gamma_ns)
    w_x = H_UEV * (ratio * (G0x * float(sr_x.F_bg) + float(rt_x.k_nr_ns)) + (Gmx + float(rt_x.k_nr_ns)) + float(rt_x.gamma_star_ns))
    kap_x = float(sr_x.kappa_meV) * 1e3
    ok2 = (abs(rt_x.detuning_XX_ueV) < 1e-6 and rel(rt_x.L_XX, kap_x / (w_x + kap_x)) < 1e-12
           and rt_x.Gamma_XX_ns > ratio * G0x * float(sr_x.F_bg))
    check("D17. generic_cavity (kappa 150 ueV << E_b): on the X line L_XX = cavity_transmission(det_XX, w_XX, kappa) (1e-12), < 0.05, "
          "Gamma_XX within ratio Gamma0 F_bg (1 + 0.05 F_P/F_bg); mode on the XX line: L_XX = kappa/(w_XX + kappa) (1e-12) and "
          "Gamma_XX > ratio Gamma0 F_bg", ok1 and ok2,
          f"L_XX {rt_c.L_XX:.4e} (want {want_L:.4e}); on XX: L_XX {rt_x.L_XX:.6f} vs {kap_x / (w_x + kap_x):.6f}, "
          f"Gamma_XX {rt_x.Gamma_XX_ns:.4f} vs ratio G0 F_bg {ratio * G0x * float(sr_x.F_bg):.4f}")

    # D18. TPE on a broadband structure: tau_XX from the new rate
    tpe_mat = "gaas_algaas_droplet"

    def tpe_ctx(struct, sparams=None):
        sp = {"schema": "fsim-composed/1", "T_K": 4.0, "material": {"kind": tpe_mat, "params": {}},
              "structure": {"kind": struct, "params": sparams or {}},
              "drive": {"kind": "tpe", "params": {"shape": leafv("gauss", ""), "fwhm_ps": {"value": 5.0, "unit": "ps", "tag": "A",
                                                                                         "source": "t"}}},
              "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "lindblad"}
        return ctx_of(sp, "lindblad")

    ct = tpe_ctx("phc_waveguide")
    cb = tpe_ctx("bulk_planar")
    ratio_t = float(ct.em.gamma_xx_ratio)
    want_t = 1e3 / (float(ct.rt.Gamma_XX_ns) + float(ct.rt.k_nr_ns) * ratio_t)
    want_b = 1e3 / (float(cb.rt.Gamma_XX_ns) + float(cb.rt.k_nr_ns) * ratio_t)
    check("D18. TPE on phc_waveguide: tau_XX_ps = 1e3/(Gamma_XX + k_nr ratio) (1e-9; Gamma_XX = ratio Gamma0 (F_bg + F_P)); the "
          "bulk_planar (F_bg 1, F_P 0) run follows its own rate",
          rel(ct.res.extra["tau_XX_ps"], want_t) < 1e-9 and rel(cb.res.extra["tau_XX_ps"], want_b) < 1e-9
          and ct.rt.Gamma_XX_ns > cb.rt.Gamma_XX_ns,
          f"phc tau_XX {ct.res.extra['tau_XX_ps']:.3f} ps hom_I {ct.res.I_single:.5f} hom_XX {ct.res.extra['hom_XX']:.5f}; "
          f"bulk tau_XX {cb.res.extra['tau_XX_ps']:.3f} ps hom_I {cb.res.I_single:.5f} hom_XX {cb.res.extra['hom_XX']:.5f}")

    em19 = em
    check("D19. hand-built rt without Gamma_XX_ns: solvers._gamma_xx = gamma_xx_ratio x Gamma0",
          solvers._gamma_xx(em19, SimpleNamespace(Gamma0_ns=2.0)) == em19.gamma_xx_ratio * 2.0
          and solvers._gamma_xx(em19, SimpleNamespace(Gamma0_ns=2.0, Gamma_XX_ns=None)) == em19.gamma_xx_ratio * 2.0)

    src = (ROOT / "fsim_core" / "compose" / "tiers.py").read_text(encoding="utf-8")
    # review 10: not just "the file exists": the gate the spec test command runs (run_all --only "verify_compose_*") must
    # actually DISCOVER verify_compose_equivalence.py
    import importlib.util as _ilu
    _spec_ra = _ilu.spec_from_file_location("_run_all_probe", ROOT / "verify" / "run_all.py")
    _ra = _ilu.module_from_spec(_spec_ra)
    _spec_ra.loader.exec_module(_ra)
    found = [q.name for q in _ra.discover("verify_compose_*")[0]]
    check("D20. legacy tiers: tiers.py does not import rates / solvers at module level, and the passthrough gate "
          "verify_compose_equivalence.py is discovered by run_all.py --only \"verify_compose_*\" (the spec test command)",
          "from . import rates" not in src and "from . import solvers" not in src and "verify_compose_equivalence.py" in found
          and "verify_compose_hom_pumped.py" in found,
          f"run_all discovers {len(found)} verify_compose_* verifiers")

    # ---------------------------------------------------------------- review 10: pumped-HOM options of the S3d scheme
    def il_run(f_rep=20.0, rate=0.25, tau_on=1.0, relax=0.0, **inputs):
        pl = DrivePlan("incoherent", "pulsed", f_rep, pump_rate_ns=rate, tau_on_ns=tau_on, relax_ns=relax, inputs=dict(inputs))
        return IL.run(pl, em, rt)

    r_0, r_eps, r_ref = il_run(), il_run(p_refill=1e-9), il_run(p_refill=0.3)
    check("D21. p_refill: p_refill -> 0+ (1e-9) is continuous with p_refill = 0 (hom_I to 1e-7 relative); p_refill 0.3 runs the "
          "refill branch (extra p_refill 0.3, the 'p_refill' note) with a finite 0 < hom_I <= hom_I_prepared",
          rel(r_eps.I_single, r_0.I_single) < 1e-7 and r_ref.extra["p_refill"] == 0.3
          and any(n_.startswith("p_refill") for n_ in r_ref.extra["notes"])
          and 0.0 < r_ref.I_single <= r_ref.extra["hom_I_prepared"] + 1e-9,
          f"p 0: {r_0.I_single:.6f}, 1e-9: {r_eps.I_single:.6f}, 0.3: {r_ref.I_single:.6f} (prepared {r_ref.extra['hom_I_prepared']:.6f})")

    r_res0 = il_run(relax=0.05)
    r_esc = il_run(relax=0.05, k0_ns=2.0, E_act_meV=0.0, T_K=4.2)
    check("D22. reservoir thermal escape (relax 50 ps, k_esc = k0 = 2/ns at E_act 0): k_esc reported, the escape note present, and "
          "the escape/re-capture jitter lowers both hom_I and the prepared-state overlap",
          r_esc.extra["k_esc_ns"] == 2.0 and any("thermal escape" in n_ for n_ in r_esc.extra["notes"])
          and r_esc.I_single < r_res0.I_single and r_esc.extra["hom_I_prepared"] < r_res0.extra["hom_I_prepared"]
          and math.isfinite(r_esc.I_single),
          f"no escape {r_res0.I_single:.5f} (prep {r_res0.extra['hom_I_prepared']:.5f}), escape {r_esc.I_single:.5f} "
          f"(prep {r_esc.extra['hom_I_prepared']:.5f})")

    r_fast = il_run(f_rep=500.0, rate=5.0, tau_on=0.05)
    r_slow = il_run(f_rep=20.0, rate=5.0, tau_on=0.05)
    left = [n_ for n_ in r_fast.extra["notes"] if "still present at the next pump onset" in n_]
    check("D23. p_left: a 2 ns period (500 MHz, Gamma ~ 1/ns) leaves > 1e-3 of an excitation at the next pump onset and says so; "
          "a 50 ns period does not carry the note",
          len(left) == 1 and not any("still present at the next pump onset" in n_ for n_ in r_slow.extra["notes"]),
          left[0][:90] if left else "no note")

    c_c = [cs[3], cs[4]]
    hi = [c.res.extra["hom"] for c in c_c]
    check("D24. HOM convergence flag (review 6): ellis2008 at tau_on 0.2 and 1 ns reports converged = True from the "
          "Richardson-difference error estimate (conv_err < 1e-6 |I|, conv_err <= the un-extrapolated h^2 estimate)",
          all(h["converged"] is True and h["conv_err"] < 1e-6 * c.d["hom_I"] and h["conv_err"] <= h["conv_err_unextrapolated"]
              for h, c in zip(hi, c_c)),
          "; ".join(f"conv_err {h['conv_err']:.2e} (h^2 {h['conv_err_unextrapolated']:.2e}), n_points {h['n_points']}" for h in hi))

    n_ok = sum(RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
