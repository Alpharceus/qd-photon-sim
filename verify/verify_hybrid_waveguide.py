"""Checks for the III-V-nanobeam-on-chip waveguide model (fsim_core/chip_materials.py, modesolver.py, hybrid_wg.py and the
`hybrid_waveguide` structure; physics brief .workers/wg/physics-brief.md).

Reference numbers the code did not produce: the widely quoted LN / SiO2 indices at 1550 nm (brief 3.3), the existing scalar
slab solver waveguide.slab_modes, the analytic TM slab root (normal-field operator), the existing phc_waveguide F_wg
formula, closed forms (Landau-Zener, Loudon beam splitter, V_pi L, the dispersive-energy ratio), the coupling-off
counterfactual (Gamma = Gamma0 F_bg), published numbers (Davanco 2017 transformer > 98 % at 1100 nm, Churaev 2023 12 %
LN participation and 8.8 / 6 V cm) and the independent recomputation in .workers/wg/physics-check-hybrid.md.
Run: python verify/verify_hybrid_waveguide.py   (exit code 0 iff all pass)
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                       # noqa: E402

from fsim_core import chip_materials as CM                               # noqa: E402
from fsim_core import device                                             # noqa: E402
from fsim_core import hybrid_wg as H                                     # noqa: E402
from fsim_core import modesolver as MS                                   # noqa: E402
from fsim_core import waveguide                                          # noqa: E402
from fsim_core.compose import registry as R                              # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


T0 = time.time()

# ---------------------------------------------------------------- 1. Sellmeier
no, ne, ns = CM.n("LN", 1550, "o"), CM.n("LN", 1550, "e"), CM.n("SiO2", 1550)
check("LN n_o(1550) = 2.211, n_e(1550) = 2.138 within 2e-3 (brief 3.3 check values)",
      abs(no - 2.211) < 2e-3 and abs(ne - 2.138) < 2e-3, f"n_o {no:.5f}, n_e {ne:.5f}")
check("SiO2 n(1550) = 1.444 within 2e-3 (Malitson check value)", abs(ns - 1.444) < 2e-3, f"{ns:.5f}")
lams = np.linspace(700, 1700, 101)
mono = {}
for mat, ax in (("SiO2", None), ("Si3N4", None), ("LN", "o"), ("LN", "e")):
    vals = np.array([CM.n(mat, l_, ax) for l_ in lams])
    mono[f"{mat}{ax or ''}"] = bool(np.all(np.diff(vals) < 0)) and all(CM.dn_dlambda(mat, l_, ax) < 0 for l_ in (700, 1200, 1700))
check("SiO2, Si3N4, LN n_o, LN n_e decrease monotonically over 700-1700 nm (and dn/dlambda < 0)", all(mono.values()), str(mono))
check("LN is negative uniaxial (n_e < n_o) at 930 and 1550 nm", CM.n("LN", 930, "e") < CM.n("LN", 930, "o") and ne < no)
check("cut/pol rule (brief 3.1): x-cut TE -> n_e, x-cut TM -> n_o, z-cut TE -> n_o, z-cut TM -> n_e",
      (CM.ln_axis("x", "TE"), CM.ln_axis("x", "TM"), CM.ln_axis("z", "TE"), CM.ln_axis("z", "TM")) == ("e", "o", "o", "e"))
ex = CM.ln_eps_diag("x", 930.0)
ez = CM.ln_eps_diag("z", 930.0)
check("LN permittivity tensors: x-cut (n_e^2, n_o^2, n_o^2), z-cut (n_o^2, n_e^2, n_o^2)",
      ex[0] == CM.n("LN", 930, "e") ** 2 and ex[1] == ex[2] == CM.n("LN", 930, "o") ** 2
      and ez[1] == CM.n("LN", 930, "e") ** 2 and ez[0] == ez[2] == CM.n("LN", 930, "o") ** 2)
check("GaAs / InP reuse the repo tables (materials.MATERIAL_EXTRA): GaAs(930) = 3.59, InP(1550) = 3.17",
      CM.n("GaAs", 930) == 3.59 and CM.n("InP", 1550) == 3.17)
try:
    CM.n("LN", 300, "e")
    ok_r = False
except ValueError:
    ok_r = True
check("outside a Sellmeier range n() raises (never extrapolates silently)", ok_r)

# ---------------------------------------------------------------- 2. solver benchmarks
for nc, nco, t in ((1.0, 3.59, 200.0), (CM.n("SiO2", 930), CM.n("Si3N4", 930), 400.0)):
    sec = MS.CrossSection((MS.Rect(nco, -1e5, 1e5, 0.0, t),), nc, (-20000.0, 20000.0, -1500.0, t + 1500.0))
    m, _ = MS.fundamental(sec, 930.0, "TE", res_nm=(800.0, 2.5), n_clad=nc)
    ref = waveguide.slab_modes([waveguide.Layer("a", nc, 1500), waveguide.Layer("c", nco, t), waveguide.Layer("b", nc, 1500)],
                               930.0)[0].n_eff
    check(f"1D slab limit (40 um wide, n {nco:.3f} / {nc:.3f}, {t:g} nm): 2D quasi-TE n_eff = waveguide.slab_modes within 2e-3",
          abs(m.n_eff - ref) < 2e-3, f"{m.n_eff:.6f} vs {ref:.6f}")


def tm_slab_root(n1, n2, d_nm, lam_nm):
    """Analytic fundamental TM root of a symmetric slab: kappa tan(kappa d/2) = (n1^2/n2^2) gamma (closed form)."""
    from scipy.optimize import brentq as _bq
    k0 = 2 * math.pi / lam_nm

    def f(n):
        ka, ga = k0 * math.sqrt(n1 * n1 - n * n), k0 * math.sqrt(n * n - n2 * n2)
        return ka * math.tan(ka * d_nm / 2) - (n1 * n1 / (n2 * n2)) * ga
    lo = max(n2, math.sqrt(max(n1 * n1 - (math.pi / (k0 * d_nm)) ** 2, 0.0))) + 1e-9
    return _bq(f, lo, n1 - 1e-9, xtol=1e-12)


# normal-field operator (physics check finding 10): slab layers along x, so the quasi-TE E_x is NORMAL to the interfaces
# and the x-weighted derivative d/dx[(1/eps_zz) d/dx(eps_xx E_x)] is exercised; analytic TM slab root (check: 2.81506)
for t_, tol in ((200.0, 2e-4), (100.0, 5e-4)):
    sec = MS.CrossSection((MS.Rect(3.59, -t_ / 2, t_ / 2, -1e5, 1e5),), 1.0, (-2000.0, 2000.0, -20000.0, 20000.0))
    m, _ = MS.fundamental(sec, 930.0, "TE", res_nm=(2.5, 800.0), n_clad=1.0)
    ref = tm_slab_root(3.59, 1.0, t_, 930.0)
    check(f"normal-field benchmark: GaAs/air slab {t_:g} nm with layers along x, quasi-TE = analytic TM root within {tol:g}"
          + (" (physics check: 2.81506)" if t_ == 200.0 else ""), abs(m.n_eff - ref) < tol, f"{m.n_eff:.6f} vs {ref:.6f}")

S = R.get("structure", "hybrid_waveguide")
dv = {p.name: p.default for p in S.params}
chip0 = H.ChipGeom(platform=dv["platform"], w_sin_nm=dv["w_sin_nm"], t_sin_nm=dv["t_sin_nm"], cladding=dv["cladding"])
beam0 = H.BeamGeom(dv["beam_material"], dv["w_beam_nm"], dv["t_beam_nm"])
sec0 = H.section(chip0, beam0, 930.0, with_beam=False)
t_ = time.time()
m_a, info_a = MS.fundamental(sec0, 930.0, "TE")
dt_mode = time.time() - t_
m_b, _ = MS.fundamental(sec0, 930.0, "TE", res_nm=930.0 / MS.DEFAULT_RES_FRACTION / 1.5)
check("mesh convergence: default SiN strip n_eff changes < 1e-3 between default and 1.5x resolution",
      abs(m_a.n_eff - m_b.n_eff) < 1e-3, f"{m_a.n_eff:.6f} vs {m_b.n_eff:.6f}")
check("solver speed: one default-resolution mode solve in < 3 s on 2 threads", dt_mode < 3.0,
      f"{dt_mode:.2f} s, {info_a['grid'].x.size * info_a['grid'].y.size} unknowns")
ef = float(np.sum(m_a.grid.ezz * m_a.e_z ** 2) / np.sum(m_a.grid.exx * m_a.e_t ** 2))
check("e_z recovered from Gauss's law and included in the energy (0 < E_z share < 0.5)", 0 < ef < 0.5, f"E_z/E_x energy {ef:.4f}")
chip_c, beam_c = H.ChipGeom("sin", 800.0, 550.0, cladding="air"), H.BeamGeom("GaAs", 300.0, 200.0)
dconv = []
for wb in (300.0, 150.0):
    sec_c = H.section(chip_c, beam_c, 930.0, True, wb)
    n_def = MS.fundamental(sec_c, 930.0, "TE")[0].n_eff
    n_fin = MS.fundamental(sec_c, 930.0, "TE", res_nm=930.0 / 120.0)[0].n_eff
    dconv.append((wb, n_def, n_fin))
check("high-contrast convergence: GaAs-on-SiN composite n_eff changes < 0.005 between lambda/60 and lambda/120 at beam "
      "widths 300 and 150 nm (physics check: <= 0.003)", all(abs(a - b) < 0.005 for _, a, b in dconv),
      ", ".join(f"{w:g} nm {a:.4f}/{b:.4f}" for w, a, b in dconv))

# ---------------------------------------------------------------- 3. t_LN = 0
c_sin = H.chip_section_mode(H.ChipGeom("sin", 1000.0, 600.0), beam0, 930.0, check_tm=False)
c_ln1 = H.chip_section_mode(H.ChipGeom("ln_on_sin", 1000.0, 600.0, t_ln_nm=1.0), beam0, 930.0, check_tm=False)
# continuity t_LN -> 0+ (review 10: t_LN = 0 is the sin section by construction, so test a real 1 nm film): first-order
# perturbation bound dn_eff <= Gamma_film (n_LN^2 - n_SiO2^2)/(2 n_eff) with a 1 nm film share of the field << 1 % [DR]
n_lnx, n_ox = CM.n("LN", 930.0, "e"), CM.n("SiO2", 930.0)
dn_bound = c_ln1["Gamma_LN_E2"] * (n_lnx ** 2 - n_ox ** 2) / (2 * c_sin["n_eff"])
check("t_LN = 1 nm LN-on-SiN is continuous with the plain SiN strip: 0 < Gamma_LN_E2 < 0.01 and |dn_eff| <= 2x the "
      "first-order bound Gamma (n_LN^2 - n_SiO2^2)/(2 n_eff) (and < 1e-3)",
      0 < c_ln1["Gamma_LN_E2"] < 0.01 and 0 < c_ln1["Gamma_LN_EO"]
      and abs(c_ln1["n_eff"] - c_sin["n_eff"]) <= max(2 * dn_bound, 1e-5) and abs(c_ln1["n_eff"] - c_sin["n_eff"]) < 1e-3,
      f"n_eff {c_sin['n_eff']:.6f} -> {c_ln1['n_eff']:.6f} (bound {dn_bound:.2e}), Gamma_LN_E2 {c_ln1['Gamma_LN_E2']:.2e}")
c_ln = H.chip_section_mode(H.ChipGeom("ln_on_sin", 1000.0, 600.0, t_ln_nm=150.0), beam0, 930.0)
c_ln2 = H.chip_section_mode(H.ChipGeom("ln_on_sin", 1000.0, 600.0, t_ln_nm=300.0), beam0, 930.0)
check("mixture trend (brief 3.1): a thicker LN film raises Gamma_LN_E2, Gamma_LN_EO and n_eff (no '< 1' bound on the "
      "electro-optic overlap, physics check finding 5)",
      0 < c_ln["Gamma_LN_E2"] < c_ln2["Gamma_LN_E2"] and 0 < c_ln["Gamma_LN_EO"] < c_ln2["Gamma_LN_EO"]
      and c_ln2["n_eff"] > c_ln["n_eff"] > c_sin["n_eff"],
      f"E2 150 nm {c_ln['Gamma_LN_E2']:.3f}, 300 nm {c_ln2['Gamma_LN_E2']:.3f}; EO {c_ln['Gamma_LN_EO']:.3f}, "
      f"{c_ln2['Gamma_LN_EO']:.3f}")
sn = CM.n("Si3N4", 930.0)
c_dn = H.chip_section_mode(H.ChipGeom("sin", 1000.0, 600.0, dn_sin=0.05), beam0, 930.0, check_tm=False)
check("SiN index offset (finding 7): token 'Si3N4@+0.05' gives eps = (n + 0.05)^2 and dn_sin > 0 raises the strip n_eff",
      abs(CM.eps_tensor(CM.offset_token("Si3N4", 0.05), 930.0)[0] - (sn + 0.05) ** 2) < 1e-12 and c_dn["n_eff"] > c_sin["n_eff"],
      f"n_eff {c_sin['n_eff']:.4f} -> {c_dn['n_eff']:.4f}")
check("n_g > n_eff for the dispersive SiN and LN-on-SiN sections", c_sin["n_g"] > c_sin["n_eff"] and c_ln["n_g"] > c_ln["n_eff"],
      f"SiN {c_sin['n_eff']:.4f}/{c_sin['n_g']:.4f}, LN-on-SiN {c_ln['n_eff']:.4f}/{c_ln['n_g']:.4f}")

# ---------------------------------------------------------------- 4. phc_waveguide equivalence (brief check iii)
em = R.get("material", "inas_gaas_sk").build({}, 4.2)
r_on = S.response({}, em, 4.2, 0.65)
on = r_on.extra["on"]
r_phc = R.get("structure", "phc_waveguide").response({"n_g": on["n_g_iiiv"], "A_eff_um2": on["A_eff_um2"]}, em, 4.2, 0.65)
check("same n_g and A_eff fed to phc_waveguide reproduce F_wg to 1e-12 relative (brief check iii)",
      abs(r_on.F_P / r_phc.F_P - 1) < 1e-12, f"{r_on.F_P:.15g} vs {r_phc.F_P:.15g}")
check("hybrid_waveguide response: kappa None, beta0 0, F_bg entered, beta = F_wg/(F_bg + F_wg)",
      r_on.kappa_meV is None and r_on.beta0 == 0.0 and r_on.F_bg == dv["F_bg"]
      and abs(on["beta"] - r_on.F_P / (r_on.F_P + r_on.F_bg)) < 1e-15)
check("eta_out = f_dir x eta_t x eta_prop x eta_coupler_out, eta_prop = 10^(-alpha L/10)",
      abs(r_on.eta_out - 0.5 * dv["eta_t"] * 10 ** (-dv["alpha_dB_cm"] * dv["L_chip_mm"] / 100.0) * dv["eta_coupler_out"]) < 1e-15)
r_m = S.response({"f_dir_mode": "mirror", "mirror_R": 1.0}, em, 4.2, 0.65)
check("perfect back mirror on an antinode: F_wg doubles and f_dir = 1 (brief 2.3)",
      abs(r_m.F_P / r_on.F_P - 2) < 1e-12 and r_m.extra["f_dir"] == 1.0)
check("A_eff evaluated at eps_dot = n_host^2 (finding 3), so F_wg is independent of the grid index at the dot",
      abs(on["eps_dot"] - em.n_host ** 2) < 1e-12, f"eps_dot {on['eps_dot']:.4f}, grid {on['eps_dot_grid']:.4f}")

# ---------------------------------------------------------------- 4b. dispersion consistency of F_wg (finding 1)
c_card = H.chain(chip_c, beam_c, lambda_nm=930.0, n_host=em.n_host, F_bg=0.3)
ng_fr, ng_d = c_card["n_g_iiiv"], c_card["n_g_iiiv_material_dispersive"]
m_c = H._fund(chip_c, beam_c, 930.0, "TE", H.default_res(930.0), True)[0]
pred = 1.0
for name, mat in (("beam", "GaAs"), ("sin", "Si3N4"), ("box", "SiO2")):
    n_i = CM.n(mat, 930.0)
    ng_i = n_i - 930.0 * CM.dn_dlambda(mat, 930.0, h_nm=5.0)      # the same 5 nm step as the solver's n_g
    pred += m_c.energy_fraction(name) * (ng_i / n_i - 1.0)
F_old_ng = c_card["F_wg"] * ng_d / ng_fr
F_old_code = F_old_ng * c_card["eps_dot_grid"] / em.n_host ** 2
print(f"    GaAs-on-SiN (300 x 200 on 800 x 550, 930 nm): n_g frozen {ng_fr:.4f}, material-dispersive {ng_d:.4f}; "
      f"F_wg (frozen n_g, eps_dot = n_host^2) {c_card['F_wg']:.4f}; with the old dispersive n_g {F_old_ng:.4f} "
      f"(old / new = {ng_d / ng_fr:.4f}); old code (dispersive n_g and grid eps at the dot) {F_old_code:.4f} "
      f"(old / new = {F_old_code / c_card['F_wg']:.4f})")
check("F_wg dispersion consistency: n_g,disp / n_g,frozen = W_disp / W_nondisp = 1 + sum_i f_i (n_g,mat,i/n_i - 1) "
      "within 1.5 % (physics check: 1.174 measured vs 1.167 predicted)", abs((ng_d / ng_fr) / pred - 1) < 0.015,
      f"ratio {ng_d / ng_fr:.4f}, closed form {pred:.4f}")
check("F_wg of the GaAs-on-SiN section (frozen n_g, one host index) within the physics check's independent 0.63-0.64 "
      "(+/- 0.02)", 0.61 <= c_card["F_wg"] <= 0.66, f"{c_card['F_wg']:.4f}")
check("F_bg class default 0.3 (finding 2): beta at the class range ends 0.15 / 0.5 bracket the entered beta",
      dv["F_bg"] == H.F_BG_DEFAULT == 0.3 and c_card["beta_F_bg_range"]["beta_at_hi"] < c_card["beta"]
      < c_card["beta_F_bg_range"]["beta_at_lo"],
      f"beta {c_card['beta']:.3f} in [{c_card['beta_F_bg_range']['beta_at_hi']:.3f}, "
      f"{c_card['beta_F_bg_range']['beta_at_lo']:.3f}]; Davanco 2017 0.70-0.74 near 1100 nm")

em_ax = replace(em, dipole="axial")
check("axial dipole on the TE mode: F_wg x AXIAL_RESIDUAL (0.05)",
      abs(S.response({}, em_ax, 4.2, 0.65).F_P / r_on.F_P - 0.05) < 1e-12)

# ---------------------------------------------------------------- 5. taper + unitaries (brief checks iv, v)
chip_t, beam_t = H.ChipGeom("sin", 800.0, 250.0), H.BeamGeom("GaAs", 500.0, 200.0)
etas = {L: H.taper_computed(chip_t, beam_t, 930.0, 60.0, L) for L in (0.0, 2.0, 10.0, 50.0, 1e7)}
sc = etas[0.0]
check("taper: a phase-matching crossing is found between tip and beam width", sc["crossing"],
      f"w_c {sc['w_cross_nm']:.1f} nm, 2 kappa {2e3 * sc['kappa_per_nm']:.4g} rad/um")
# narrow tip (review 3): 60 nm < 5 x 15.5 nm, so the scan refines its grid to w_tip / 5 = 12 nm
res_t = 60.0 / H.TIP_CELLS
check("narrow tip: a 60 nm tip (< 5 default grid steps of 15.5 nm) makes the taper scan refine its grid to w_tip/5 = 12 nm "
      "(tip_resolved True, with a note)", abs(sc["res_nm"] - res_t) < 1e-12 and sc["tip_resolved"] is True
      and any("refined grid step" in n_ for n_ in sc["notes"]), f"res {sc['res_nm']:g} nm")
sc_user = H.taper_computed(chip_t, beam_t, 930.0, 60.0, 50.0, res_nm=930.0 / MS.DEFAULT_RES_FRACTION)
check("narrow tip with a user-set grid (res_nm = lambda/60): tip_resolved False and lz_valid False with an "
      "'under-resolved' note", sc_user["tip_resolved"] is False and sc_user["lz_valid"] is False
      and any("under-resolved" in n_ for n_ in sc_user["notes"]))
# independent adiabatic limit (review 10): with no level crossing inside the x-even class the adiabatic theorem keeps the
# mode ORDER, so the full-width fundamental arrives as the tip's highest-n_eff x-even supermode; its overlap with the
# chip mode, from direct mode solves on the scan grid, is the L -> inf eta_t
sec_tip = H.section(chip_t, beam_t, 930.0, True, 60.0)
tip_modes, _ = MS.solve(sec_tip, 930.0, "TE", n_modes=8, res_nm=res_t)
tip0 = [m_ for m_ in tip_modes if not np.isfinite(m_.parity) or m_.parity > 0][0]
m_chip_t = MS.fundamental(H.section(chip_t, beam_t, 930.0, with_beam=False), 930.0, "TE", res_nm=res_t)[0]
o_ad = m_chip_t.overlap(tip0)
check("eta_t (L = 1e7 um) = overlap of the chip mode with the tip's highest-n_eff x-even supermode (adiabatic theorem, "
      "solved directly) within 1e-9, and > 0.95", abs(etas[1e7]["eta_t"] - o_ad) < 1e-9 and o_ad > 0.95,
      f"{etas[1e7]['eta_t']:.6f} vs {o_ad:.6f}")
m_full_t = MS.fundamental(H.section(chip_t, beam_t, 930.0, with_beam=True), 930.0, "TE", res_nm=res_t)[0]
o_sud = m_chip_t.overlap(m_full_t)
check("zero-length taper = sudden limit: eta_t = overlap of the full-width composite mode with the chip mode on the scan "
      "grid (finding 9)", abs(etas[0.0]["eta_t"] - o_sud) < 1e-12 and etas[0.0]["lz_valid"] is False,
      f"{etas[0.0]['eta_t']:.6f} vs {o_sud:.6f}")
kl = {L: etas[L]["kappa_L"] for L in (2.0, 10.0)}
check(f"Landau-Zener validity flag: lz_valid iff kappa L >= {H.KAPPA_L_MIN:g} and the crossing is neither cut-off-limited "
      "nor under-resolved (with a note for each reason)",
      all(etas[L]["lz_valid"] == (kl[L] >= H.KAPPA_L_MIN and not sc["cutoff_limited"] and sc["tip_resolved"]) for L in kl)
      and all(any("kappa L" in n_ for n_ in etas[L]["notes"]) for L in kl if kl[L] < H.KAPPA_L_MIN)
      and all(any("cut-off-limited" in n_ for n_ in etas[L]["notes"]) for L in kl if sc["cutoff_limited"]),
      ", ".join(f"L {L:g} um: kappa L {kl[L]:.2f} valid {etas[L]['lz_valid']}" for L in kl)
      + f"; cut-off-limited {sc['cutoff_limited']}")
# cut-off-limited anticrossing (review 2): GaAs 500 -> 60 nm on a 250 nm SiN strip has no guided supermode pair below the
# gap minimum (dDbeta_dw_below n/a), so the minimum is set by a cut-off: lz_valid False at every length
check("cut-off-limited anticrossing (GaAs on 800 x 250 nm SiN, tip 60 nm: no supermode pair on the narrow side): "
      "cutoff_limited True and lz_valid False even at kappa L >= 3",
      sc["cutoff_limited"] is True and sc["dDbeta_dw_below"] is None and all(etas[L]["lz_valid"] is False for L in etas)
      and kl[10.0] >= H.KAPPA_L_MIN, f"kappa L at 10 um {kl[10.0]:.2f}")
seq = [etas[L]["eta_t"] for L in (2.0, 10.0, 50.0, 1e7)]
check("eta_t increases monotonically with taper length (L > 0)", all(b_ >= a_ for a_, b_ in zip(seq, seq[1:])),
      str([round(x, 4) for x in seq]))
check("anticrossing located in the composite structure: hyperbola slopes on both sides reported (n/a beyond a cut-off), the larger one used",
      sc["dDbeta_dw"] == max(x for x in (sc["dDbeta_dw_below"], sc["dDbeta_dw_above"]) if x)
      and sc["w_cross_isolated_nm"] is not None,
      f"w_0 {sc['w_cross_nm']:.1f} nm (isolated {sc['w_cross_isolated_nm']:.1f}), a below / above "
      + " / ".join("n/a" if x is None else f"{x * 1e6:.4g}" for x in (sc["dDbeta_dw_below"], sc["dDbeta_dw_above"]))
      + " rad/um^2")

# published / independent taper numbers
chip_dv, beam_dv = H.ChipGeom("sin", 800.0, 550.0, cladding="air"), H.BeamGeom("GaAs", 300.0, 200.0)
t_930 = H.taper_computed(chip_dv, beam_dv, 930.0, 100.0, 20.0)
check("physics check recomputation, GaAs-on-SiN 930 nm: minimum supermode gap at w ~ 150 nm (+/- 5) with 2 kappa = "
      "1.149 rad/um (+/- 3 %), and P_ad = 0.913 (+/- 0.015) with a ~ 85 rad/um^2",
      abs(t_930["w_cross_nm"] - 150.0) <= 5.0 and abs(2e3 * t_930["kappa_per_nm"] / 1.149 - 1) < 0.03
      and abs(t_930["P_adiabatic"] - 0.913) < 0.015,
      f"w_0 {t_930['w_cross_nm']:.1f} nm, 2 kappa {2e3 * t_930['kappa_per_nm']:.4f} rad/um, a {t_930['dDbeta_dw'] * 1e6:.1f} "
      f"rad/um^2, P_ad {t_930['P_adiabatic']:.4f}, eta_t {t_930['eta_t']:.4f}")
t_1100 = H.taper_computed(chip_dv, beam_dv, 1100.0, 100.0, 20.0)
check("Davanco 2017 transformer (GaAs 300 -> 100 nm over 20 um on 800 x 550 nm Si3N4, air) at 1100 nm: eta_t >= 0.98 "
      "('Maximum efficiency in excess of 98% is achieved over a >200 nm wavelength range', refs/davanco2017.txt l. 335-336)",
      t_1100["eta_t"] >= 0.98, f"{t_1100['eta_t']:.4f}")
k_, a_ = 0.1, 0.05
P_lz = H.landau_zener(k_, a_)
U = H.cmt_unitary(-a_ * 1500.0, a_ * 1500.0, k_, 3000.0, n_steps=150000)
check("coupled-mode integration through the crossing: transfer |U_21|^2 = Landau-Zener 1 - exp(-2 pi k^2/a) within 0.01",
      abs(abs(U[1, 0]) ** 2 - P_lz) < 0.01, f"{abs(U[1, 0]) ** 2:.5f} vs {P_lz:.5f}")
# review 10: the product of exact step exponentials is unitary by construction; test it against an INDEPENDENT integration
# of the same coupled-mode ODE (adaptive Runge-Kutta, not norm-preserving by construction)
from scipy.integrate import solve_ivp                                    # noqa: E402
db0, db1, kap_, Lc = -0.02, 0.03, 0.004, 2500.0


def _cmt_rhs(z, y):
    a = y[:2] + 1j * y[2:]
    db = db0 + (db1 - db0) * z / Lc
    d = -1j * np.array([0.5 * db * a[0] + kap_ * a[1], kap_ * a[0] - 0.5 * db * a[1]])
    return np.concatenate([d.real, d.imag])


U_cmt = H.cmt_unitary(db0, db1, kap_, Lc, n_steps=20000)
cols, norms = [], []
for j in range(2):
    y0 = np.zeros(4)
    y0[j] = 1.0
    sol = solve_ivp(_cmt_rhs, (0.0, Lc), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    a_end = sol.y[:2, -1] + 1j * sol.y[2:, -1]
    cols.append(a_end)
    norms.append(abs(np.vdot(a_end, a_end) - 1.0))
U_ivp = np.array(cols).T
d_u = float(np.abs(np.abs(U_cmt) - np.abs(U_ivp)).max())
check("coupled-mode taper: product of exact 2x2 steps (cmt_unitary) == independent DOP853 integration of the same ODE "
      "(|U_ij| within 1e-6; the integrator conserves |a|^2 to 1e-8 without being built to)",
      d_u < 1e-6 and max(norms) < 1e-8 and H.unitarity_error(U_cmt) < 1e-10,
      f"max ||U| diff| {d_u:.2e}, integrator norm drift {max(norms):.1e}, transfer |U21|^2 {abs(U_cmt[1, 0]) ** 2:.4f}")
ch3 = [H.loss_beamsplitter(x) for x in (0.9, 0.7, 0.5)]
eta3 = 0.9 * 0.7 * 0.5
psi = np.array([1.0, 0.0], dtype=complex)
for B_ in ch3:                                           # signal mode through three Loudon stages, a fresh vacuum each
    psi = np.array([(B_ @ np.array([psi[0], 0.0]))[0], 0.0])
check("three cascaded Loudon vacuum-port stages transmit eta1 eta2 eta3 of the signal power (linear loss multiplies)",
      abs(abs(psi[0]) ** 2 - eta3) < 1e-14, f"{abs(psi[0]) ** 2:.15f} vs {eta3:.15f}")

# ---------------------------------------------------------------- 6/7. coupling on/off and example cards
r_off = S.response({"coupling": 0}, em, 4.2, 0.65)
check("coupling OFF: F_P == 0 and eta_out == 0, F_bg unchanged (brief 5)",
      r_off.F_P == 0.0 and r_off.eta_out == 0.0 and r_off.F_bg == r_on.F_bg and r_off.extra["on"]["F_wg"] == r_on.F_P)
xo, xn = r_off.extra, r_on.extra
check("coupling OFF: every top-level extra key carries the OFF value (F_wg, beta, beta_R, eta_chip_out = 0), emission-path "
      "keys are dropped, chip-guide keys equal the ON ones (finding 8)",
      all(xo[k] == 0.0 for k in ("F_wg", "beta", "beta_R", "eta_chip_out"))
      and not any(k in xo for k in ("f_dir", "eta_t", "eta_prop", "A_eff_um2", "n_g_iiiv"))
      and all(xo[k] == xn[k] for k in ("n_eff", "n_g", "Gamma_LN_E2", "Gamma_LN_EO", "mode_count"))
      and xn["beta"] > 0, f"OFF top-level keys {sorted(k for k in xo if k not in ('on', 'off', 'geometry'))}")
tb_ref = (em.gamma0_ns * (r_on.F_bg + r_on.F_P) + em.k_nr_ns) / (em.gamma0_ns + em.k_nr_ns)
check("coupling OFF reports tau_bulk / tau_on = (Gamma0 (F_bg + F_wg) + k_nr)/(Gamma0 + k_nr), the measurable ratio, and "
      "labels OFF 'guided channel removed'",
      abs(xo["tau_bulk_over_tau_on"] / tb_ref - 1) < 1e-12 and "guided channel removed" in xo["off"]["label"]
      and "only the background channel" in r_off.notes[0], f"{xo['tau_bulk_over_tau_on']:.4f}")
CARDS = ("example-gaas-on-sin", "example-gaas-on-lnsin", "example-inp-on-tfln")
for cid in CARDS:
    d = device.DeviceDesign.load(ROOT / "cards" / "composed" / f"{cid}.yaml")
    sp = d.composed
    s_on = device.evaluate(d)["scalars"]
    mat = sp["material"]
    em_c = R.get("material", mat["kind"]).build({k: x["value"] for k, x in (mat.get("params") or {}).items()},
                                               float(sp["T_K"]["value"]))
    sv = {k: x["value"] for k, x in sp["structure"]["params"].items()}
    resp = S.response(sv, em_c, float(sp["T_K"]["value"]), 0.65)
    e = resp.extra
    print(f"    {cid}: valid {s_on['valid']} F_wg {e['F_wg']:.4f} F_bg {resp.F_bg:g} beta {s_on['beta']:.4f} "
          f"(F_bg 0.15-0.5: {e['beta_F_bg_range']['beta_at_hi']:.3f}-{e['beta_F_bg_range']['beta_at_lo']:.3f}) "
          f"eta_t {e['eta_t']:.4f} eta_prop {e['eta_prop']:.4f} eta_chip_out {e['eta_chip_out']:.4f} n_eff {e['n_eff']:.4f} "
          f"n_g {e['n_g']:.4f} Gamma_LN_E2 {e['Gamma_LN_E2']:.4f} Gamma_LN_EO {e['Gamma_LN_EO']:.4f} V_pi_L "
          f"{'None' if e['V_pi_L_Vcm'] is None else '>= ' + format(e['V_pi_L_Vcm'], '.3f')} V cm  g2 {s_on['g2_0']:.4g} "
          f"HOM V_raw {s_on['hom_V_raw']:.4f} brightness (B_first_lens) {s_on['B_first_lens']:.4f}")
    if float(sp["T_K"]["value"]) < 77:
        check(f"{cid}: T < 77 K flags the 300 K III-V / LN indices in the notes (finding 7)",
              any("room-temperature values used at cryogenic" in n_ for n_ in resp.notes))
    check(f"{cid}: evaluates valid through device.evaluate (platform composed), 0 < beta < 1 with coupling on",
          s_on["valid"] is True and 0 < s_on["beta"] < 1, str(s_on["invalid_reasons"]))
    tp = e["on"].get("taper")
    if tp:
        print(f"    {cid} taper: crossing {tp['crossing']} kappa L {tp['kappa_L']} cut-off-limited {tp['cutoff_limited']} "
              f"tip resolved {tp['tip_resolved']} (grid {tp['res_nm']:.3g} nm) lz_valid {tp['lz_valid']}")
        check(f"{cid}: computed-taper flags consistent: lz_valid only with kappa L >= {H.KAPPA_L_MIN:g}, no cut-off limit and "
              "a resolved tip; every reason for lz_valid False is in the notes",
              (tp["lz_valid"] is True) == (tp["tip_resolved"] and (not tp["crossing"] or (
                  tp["kappa_L"] >= H.KAPPA_L_MIN and not tp["cutoff_limited"])))
              and (not tp["cutoff_limited"] or any("cut-off-limited" in n_ for n_ in resp.notes))
              and (tp["tip_resolved"] or any("under-resolved" in n_ for n_ in resp.notes)))
    sp["structure"]["params"]["coupling"]["value"] = 0
    s_off = device.evaluate(d)["scalars"]
    F_bg = float(sv.get("F_bg", dv["F_bg"]))
    tau_ref = 1e3 / (em_c.gamma0_ns * F_bg + em_c.k_nr_ns)
    check(f"{cid}: coupling 0 gives brightness 0, beta 0 and the lifetime with only the background channel F_bg, "
          "1/(Gamma0 F_bg + k_nr)",
          s_off["B_first_lens"] == 0.0 and s_off["beta"] == 0.0 and abs(s_off["tau_ps"] / tau_ref - 1) < 1e-9,
          f"tau {s_off['tau_ps']:.6g} vs {tau_ref:.6g} ps")
    if cid == "example-gaas-on-sin":
        sp["structure"]["params"]["coupling"]["value"] = 1
        sp["structure"]["params"]["eta_coupler_out"]["value"] = 0.5
        s_half = device.evaluate(d)["scalars"]
        check("linear loss changes brightness only: eta_coupler_out 1 -> 0.5 halves B and leaves g2 and HOM unchanged (brief 2.6)",
              abs(s_half["B_first_lens"] / s_on["B_first_lens"] - 0.5) < 1e-12 and s_half["g2_0"] == s_on["g2_0"]
              and s_half["hom_V_raw"] == s_on["hom_V_raw"])
        print(f"    (Davanco 2017 FDTD reports > 98 % for its 20 um transformer near 1100 nm [V] (reproduced above: "
              f"{t_1100['eta_t']:.4f}); this card's computed eta_t at 930 nm is {e['eta_t']:.4f}: a comparison, not a fit)")
    if cid == "example-inp-on-tfln":
        print(f"    (Aghaeimeibodi 2018 computes 40.1 % InP -> LN for its 5 um taper [V]; computed here {e['eta_t']:.4f} with an "
              "assumed 100 nm tip and 300 nm etch: a comparison, not a fit)")

# ---------------------------------------------------------------- electro-optics
vpl = H.vpi_L_Vcm(1550.0, 6.0, 2.138, 31.0, 0.5)
check("V_pi L = lambda g/(n^3 r33 Gamma) by hand: 1550 nm, 6 um, n_e 2.138, 31 pm/V, Gamma 0.5",
      abs(vpl - 1.55e-6 * 6e-6 / (2.138 ** 3 * 31e-12 * 0.5) * 100) < 1e-12, f"{vpl:.4f} V cm")
n_e1550 = CM.n("LN", 1550.0, "e")
for g_um, gam, meas, ref_chk, quote in ((6.0, 0.38, 8.8, 8.08, "'a confinement of 38%' ... 'V_pi L product of approximately "
                                         "8.8 V cm' (refs/churaev2023.txt l. 244-249)"),
                                        (5.5, 0.52, 6.0, 5.41, "'up to 52%' ... '5.5 um' ... 'V_pi L ~ 6 V cm' (l. 250-253)")):
    v_ = H.vpi_L_Vcm(1550.0, g_um, n_e1550, 31.0, gam)
    check(f"Churaev 2023 V_pi L, Gamma {gam:g}, gap {g_um:g} um: formula = physics check {ref_chk:g} V cm within 1 %, and a "
          f"lower bound within 10 % of the measured {meas:g} V cm ({quote})",
          abs(v_ / ref_chk - 1) < 0.01 and 0.9 * meas <= v_ <= meas, f"{v_:.3f} V cm")
for w_um in (1.5, 2.0):
    ch = H.ChipGeom("ln_on_sin", w_um * 1e3, 950.0, t_ln_nm=300.0, t_gap_nm=100.0, cut="x", cladding="air")
    cs = H.chip_section_mode(ch, beam0, 1550.0, check_tm=False)
    check(f"Churaev 2023 geometry (950 nm Si3N4, {w_um:g} um wide, 100 nm SiO2, 300 nm x-cut LN, 1550 nm): plain field "
          "fraction Gamma_LN_E2 = their 12 % within 0.015 ('Gamma = int_LiNbO3 |E|^2 dS / int_Omega |E|^2 dS = 12%', "
          "refs/churaev2023.txt l. 229-236; physics check 0.108-0.123)", abs(cs["Gamma_LN_E2"] - 0.12) <= 0.015,
          f"E2 {cs['Gamma_LN_E2']:.4f}, EO {cs['Gamma_LN_EO']:.4f}")
r_ln = S.response({"platform": "ln_on_sin", "t_sin_nm": 600.0, "w_sin_nm": 1000.0}, em, 4.2, 0.65)
check("LN-on-SiN response reports Gamma_LN_E2 > 0, Gamma_LN_EO > 0 and a finite V_pi L labelled a lower bound; SiN-only "
      "reports V_pi L None",
      r_ln.extra["Gamma_LN_E2"] > 0 and r_ln.extra["Gamma_LN_EO"] > 0 and r_ln.extra["V_pi_L_Vcm"] > 0
      and r_ln.extra["V_pi_L_bound"] == "lower bound" and any("V_pi L >=" in n_ for n_ in r_ln.notes)
      and r_on.extra["V_pi_L_Vcm"] is None,
      f"Gamma_LN_E2 {r_ln.extra['Gamma_LN_E2']:.3f}, Gamma_LN_EO {r_ln.extra['Gamma_LN_EO']:.3f}, V_pi L >= "
      f"{r_ln.extra['V_pi_L_Vcm']:.3f} V cm")
em_red = R.get("material", "inp_gainp_red").build({}, 4.2)
r_red = S.response({}, em_red, 4.2, 0.65)
check("a GaAs beam at 670 nm is a named incompatibility (absorbing), neutral response with the entered F_bg, never an "
      "exception", r_red.F_P == 0.0 and r_red.eta_out == 0.0 and "absorbs" in r_red.extra.get("incompatible", "")
      and r_red.F_bg == dv["F_bg"])

# ---------------------------------------------------------------- 8. failure paths through device.evaluate (review 1)
base_card = device.DeviceDesign.load(ROOT / "cards" / "composed" / "example-gaas-on-sin.yaml")


def dev_with(params, material=None, coupling=None):
    """The example-gaas-on-sin device with its structure params REPLACED by `params` (registry defaults otherwise)."""
    import copy as _copy
    d_ = _copy.deepcopy(base_card)
    sp_ = d_.composed
    sp_["structure"]["params"] = {k: {"value": x, "unit": S.param(k).unit, "tag": "A", "source": "verify"}
                                  for k, x in params.items()}
    if coupling is not None:
        sp_["structure"]["params"]["coupling"] = {"value": coupling, "unit": "1", "tag": "A", "source": "verify"}
    if material:
        sp_["material"] = {"kind": material, "params": {}}
    return d_


def raises(d_):
    try:
        device.evaluate(d_)
        return ""
    except ValueError as ex_:
        return str(ex_)


ERR = {"rib etch deeper than the film (tfln, t_LN 300, etch 400)": ({"platform": "tfln", "ln_profile": "rib",
                                                                     "t_ln_nm": 300.0, "ln_etch_nm": 400.0}, "cannot exceed"),
       "unetched film on tfln (no lateral guide)": ({"platform": "tfln", "ln_profile": "film"}, "needs a rib"),
       "t_LN = 0 on tfln": ({"platform": "tfln", "t_ln_nm": 0.0}, "t_ln_nm > 0"),
       "taper tip not narrower than the beam (w_tip 600 > w_beam 500)": ({"eta_t_mode": "computed", "w_tip_nm": 600.0},
                                                                          "w_tip_nm"),
       "unknown platform enum": ({"platform": "soi"}, "not in choices"),
       "grid step far too fine (res_nm 1 nm: > 3e5 unknowns)": ({"res_nm": 1.0}, "exceeds the cap")}
for lab, (prm, key) in ERR.items():
    msg = raises(dev_with(prm))
    check(f"input error -> ValueError through device.evaluate (spec / validation path): {lab}", key in msg, msg[:140])

em_dev = R.get("material", "inas_gaas_sk").build({}, 4.2)
s_red = device.evaluate(dev_with({}, material="inp_gainp_red"))["scalars"]
check("red InP/GaInP dot on the default GaAs beam: device.evaluate gives valid False with the named 'absorbs' reason (no "
      "silent valid zero)", s_red["valid"] is False and any("absorbs" in r_ for r_ in s_red["invalid_reasons"]),
      str(s_red["invalid_reasons"])[:160])
bad = {"w_beam_nm": 100.0, "t_beam_nm": 50.0, "w_sin_nm": 100.0, "t_sin_nm": 50.0, "F_bg": 0.4}
for cpl in (1, 0):
    s_bad = device.evaluate(dev_with(bad, coupling=cpl))["scalars"]
    tau_bg = 1e3 / (em_dev.gamma0_ns * 0.4 + em_dev.k_nr_ns)
    check(f"geometry that guides no mode (100 x 50 nm beam and strip), coupling {cpl}: valid False with 'mode solve "
          "failed', B = 0, and the lifetime keeps the ENTERED F_bg 0.4: tau = 1/(Gamma0 F_bg + k_nr)",
          s_bad["valid"] is False and any("mode solve failed" in r_ for r_ in s_bad["invalid_reasons"])
          and s_bad["B_first_lens"] == 0.0 and abs(s_bad["tau_ps"] / tau_bg - 1) < 1e-9,
          f"tau {s_bad['tau_ps']:.6g} vs {tau_bg:.6g} ps")
s_tf = device.evaluate(dev_with({"platform": "tfln"}))["scalars"]
r_tf = S.response({"platform": "tfln"}, em_dev, 4.2, 0.65)
check("registry defaults on platform tfln (ln_profile auto -> rib: 300 nm film, 150 nm etch, 1200 nm ridge) are a guided, "
      "valid device with 0 < beta < 1 through device.evaluate",
      s_tf["valid"] is True and 0 < s_tf["beta"] < 1 and r_tf.extra["geometry"]["chip"]["ln_etch_nm"] == 150.0
      and "incompatible" not in r_tf.extra, f"beta {s_tf['beta']:.4f}, n_eff {r_tf.extra['n_eff']:.4f}")
r_lf = S.response({"platform": "ln_on_sin"}, em_dev, 4.2, 0.65)
check("ln_profile auto keeps the unetched (Churaev 2023) film on ln_on_sin: etch 0 in the painted geometry",
      r_lf.extra["geometry"]["chip"]["ln_etch_nm"] == 0.0)

# ---------------------------------------------------------------- 9. window margin (review 4)
chip_lm = H.ChipGeom("ln_on_sin", 1000.0, 600.0, t_ln_nm=300.0, t_gap_nm=100.0, cut="x", cladding="air")
beam_lm = H.BeamGeom("GaAs", 500.0, 200.0)
chip_fit, mnotes = H.fit_margins(chip_lm, beam_lm, 930.0)
res_lm = H.default_res(930.0)
m_fit, i_fit = H._fund(chip_fit, beam_lm, 930.0, "TE", res_lm, False)
k0_ = 2 * math.pi / 930.0
need = 5.0 / (k0_ * math.sqrt(m_fit.n_eff ** 2 - i_fit["n_clad_cols"] ** 2))
check("weak LN-film mode (LN-on-SiN example, 930 nm): the lateral margin is enlarged to >= 5/(k0 sqrt(n_eff^2 - n_clad^2)) "
      "of the re-solved mode, with a note", chip_fit.margin_x_nm >= need > H.margin_nm(930.0) and len(mnotes) == 1
      and "enlarged" in mnotes[0], f"margin {chip_fit.margin_x_nm:g} nm >= need {need:.0f} nm (default {H.margin_nm(930.0):g})")
chip_2x = replace(chip_fit, margin_x_nm=2 * chip_fit.margin_x_nm)
m_2x, _ = H._fund(chip_2x, beam_lm, 930.0, "TE", res_lm, False)
m_def, _ = H._fund(chip_lm, beam_lm, 930.0, "TE", res_lm, False)
g1, g2_, g0 = m_fit.field_fraction("ln"), m_2x.field_fraction("ln"), m_def.field_fraction("ln")
check("margin convergence: Gamma_LN_E2 and n_eff of the LN-on-SiN example agree within 0.5 % (n_eff 1e-4) between the fitted "
      "margin and twice it", abs(g1 / g2_ - 1) < 0.005 and abs(m_fit.n_eff - m_2x.n_eff) < 1e-4,
      f"Gamma_LN_E2 default margin {g0:.4f}, fitted {g1:.4f}, 2x {g2_:.4f}; n_eff {m_fit.n_eff:.5f} / {m_2x.n_eff:.5f}")

print(f"({time.time() - T0:.1f} s)")
n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} hybrid_waveguide checks passed")
sys.exit(0 if n_ok == len(RESULTS) else 1)
