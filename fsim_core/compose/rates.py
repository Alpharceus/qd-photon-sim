"""Purcell-modified rates of one (emitter, structure) pair (design 1.4, 2.3).

    Gamma = Gamma0 (F_bg + F_P L)          radiative rate into the photon channel   [DR]
    beta  = (beta0 F_bg + F_P L)/(F_bg + F_P L)                                      [DR]
    k_nr                                   photonless loss, kept separate (not Purcell-enhanced)
    Gamma_XX = ratio Gamma0 (F_bg + F_P L_XX)  biexciton radiative rate (wg-hom-electrical) [A]

The XX line (XX -> X, detuned from the X line by delta_xx_meV = -E_b) sees the same structure: F_bg always (the broadband
decay into everything except the cavity mode), the cavity channel through its own overlap L_XX = 1 for broadband structures
(kappa None) and L_XX = cavity_transmission(det_XX, w_XX, kappa) otherwise, det_XX = detuning + 1e3 delta_xx_meV (XX line minus
mode) and w_XX = hbar (ratio (Gamma_bg + k_nr) + (Gamma + k_nr) + gamma*) (the XX level's non-cavity decay, the final-state X
total decay including its Purcell channel, the X pure dephasing) [A]. F_P is taken at the X wavelength (no structure exposes
F_P(lambda); a slow-light PhC waveguide near its band edge would be dispersive on the E_b scale, not modelled) [A]. Phonon
dressing of L_XX exactly where the X line is dressed [A]. k_XX = ratio k_nr is unchanged.

r4-cavity A (corrected by the r4 review, item A): for a COMPUTED / simulated F_P (StructureResponse.F_P_source) the cavity
channel sees the WHOLE phonon-dressed emission spectrum once, F_P L -> F_P L_spec with
L_spec = (Z L + t_sb)/(Z + sb) (observables.cavity_sideband_parts; Z the ZPL weight, t_sb the sideband overlap with the cavity
Lorentzian at the sideband's own position, sb the sideband area). L_ph := L_spec/L is kept for the note and the tests (the earlier
form F_P L L_ph with L_ph = Z_eff = (Z + t_sb)/(Z + sb) multiplied the sideband term by L a second time); L_spec = L
otherwise (bit-identical).

L is the overlap of the DOT line with the cavity Lorentzian
(spectral.cavity_transmission):

    w_dot = hbar (Gamma_bg + k_nr + gamma*_repo)       [ueV, hbar in ueV ns]
    L     = cavity_transmission(detuning, w_dot, kappa)

with Gamma_bg = Gamma0 F_bg the decay into everything EXCEPT the cavity mode
[DR]. Adiabatic elimination of the cavity gives the cavity-channel rate
R = 4 g^2/(kappa + gamma_d) x Lorentzian(Delta; kappa + gamma_d) with
gamma_d = Gamma_bg + k_nr + gamma*_repo the dot's own dephasing/decay width;
the Purcell-enhanced rate is the OUTPUT of that channel, not part of the
width the cavity filter sees, so there is no self-consistent root solve
[DR; review finding 2]. (Tomm 2021: L 0.89 -> 0.987, tau 54.2 -> ~49 ps with
the old Purcell-broadened width, measured 47.5 ps.) The same expression is
used by resonant_source.source_rates. Broadband structures (kappa None)
have L = 1.

Units and conventions (physics brief section 2): rates in 1/ns, energies in meV,
hbar = 6.582e-4 meV ns. gamma* is the REPO pure-dephasing rate = 2 x the
textbook 1/T2*: the e-g coherence decays at (Gamma + k + gamma*)/2, so the HOM
overlap is Gamma/(Gamma + gamma*_repo). F_P is the ADDITIONAL rate ratio
(total = F_bg + F_P L).

Strong-coupling flag [DR]. The weak-coupling (Purcell) model needs
g < (kappa + Gamma_bg + gamma*_repo)/4, i.e. the textbook condition
g > (kappa + gamma_tot)/4 with gamma_tot = Gamma_bg + 2 gamma*_textbook. Here
Gamma_bg = Gamma0 F_bg is the emitter decay into everything EXCEPT the cavity
mode (the cavity-mediated part is what the coupling competes with, so the
Purcell-enhanced Gamma must not enter) and the photonless loss k_nr is included
like everywhere else (g > (kappa + Gamma_bg + k_nr + gamma*_repo)/4). Regime
"strong" when the inequality is reversed. The JC flag of brief section 3 is jc_recommended = 4 g/kappa > 0.5
(adiabatic-elimination error ~ (2g/kappa)^2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace as _dc_replace
from typing import Optional

from .. import lindblad as lb
from ..spectral import cavity_transmission
from .types import EmitterModel, Rates, StructureResponse

GAMMA_STAR_CONVENTION = (r"repo $\gamma^{*}$ is the pure-dephasing linewidth $\Gamma_{\mathrm{ph}} = 2\gamma_{\mathrm{ph}} = 2/T_2^{*}$ "
                         r"(Scully-Zubairy $\gamma_{\mathrm{ph}}$ = coherence decay rate): the $e$-$g$ coherence decays at "
                         r"$(\Gamma + k_{\mathrm{nr}} + \Gamma_{\mathrm{ph}})/2$ and $I = \Gamma/(\Gamma + \Gamma_{\mathrm{ph}})$")


@dataclass(frozen=True)
class RatesEx(Rates):
    """Rates plus the cavity quantities the solvers need (an extension of
    types.Rates, which stays untouched). All angular rates in 1/ns."""
    jc_recommended: bool = False
    g_ns: float = 0.0                       # JC coupling (0 = no cavity mode)
    kappa_ns: Optional[float] = None
    detuning_ueV: float = 0.0               # emitter minus cavity, ueV
    cav_minus_dot_ns: float = 0.0           # omega_cavity - omega_dot, 1/ns
    Gamma_bg_ns: float = 0.0                # Gamma0 F_bg: decay not into the cavity mode
    Gamma0_ns: float = 0.0                  # bare radiative rate
    linewidth_ueV: float = 0.0              # emitter FWHM hbar (Gamma + k_nr + gamma*) (Purcell-broadened, informational)
    dot_linewidth_ueV: float = 0.0          # width used for L: hbar (Gamma_bg + k_nr + gamma*), no Purcell channel
    beta0: float = 0.0                      # background-channel collected fraction (the structure's beta0)
    L_ph: float = 1.0                       # r4-cavity A: L_spec/L (1 = not applied)
    L_spec: float = 0.0                     # r4 review A: full spectral overlap (Z L + t_sb)/(Z + sb) (= L when the dressing is off)
    ph_model: object = None                 # PhononParams when the cavity channel is phonon dressed (apply_pump recomputes L_spec), else None
    T_K: float = 0.0
    Gamma_XX_ns: Optional[float] = None     # biexciton radiative rate ratio Gamma0 (F_bg + F_P L_XX); None = not computed (hand-built rt)
    L_XX: float = 1.0                       # cavity overlap of the XX line (1 = broadband)
    detuning_XX_ueV: float = 0.0            # XX line minus cavity mode
    gamma_xx_ratio: float = 0.0             # the bare ratio used (kept so apply_pump can recompute)


def _xx_overlap(det_XX_ueV, w_XX_ueV, kappa_ueV, ph_model, T_K):
    """L_XX of the XX line: the cavity Lorentzian at the XX line, phonon dressed like the X line when ph_model is set."""
    L_XX = float(cavity_transmission(det_XX_ueV, w_XX_ueV, kappa_ueV))
    if ph_model is not None:
        from .observables import cavity_sideband_parts
        Z, t_sb, sb = cavity_sideband_parts(ph_model, float(T_K), kappa_ueV * 1e-3, det_XX_ueV * 1e-3, w_XX_ueV * 1e-3)
        L_XX = (Z * L_XX + t_sb) / (Z + sb)
    return L_XX


def apply_pump(rt: RatesEx, P_ns: float) -> RatesEx:
    """Rates of the same emitter/structure with the cw incoherent pump P = r (1 + p) added to the dot line width
    (R2, ch08 eq. dp-lor: FWHM = Gamma + k + P + Gamma_ph):

        w_dot = hbar (Gamma_bg + k_nr + gamma*_repo + P)     ->  L, Gamma, beta recomputed.

    Needs the cavity data kept in `rt` (kappa, detuning, F_P L); without a cavity (L = 1) nothing depends on w_dot and
    `rt` is returned unchanged. A pure function of `rt` so the solvers can call it once the pump rate is known
    (the planner needs Gamma to set r, so combine() itself cannot include P)."""
    P = float(P_ns)
    if not (P > 0.0) or rt.kappa_ns is None or rt.kappa_ns <= 0.0 or rt.Gamma0_ns <= 0.0 or rt.L <= 0.0:
        return rt
    h = lb.HBAR_MEV_NS * 1e3
    G0, k, gs = float(rt.Gamma0_ns), float(rt.k_nr_ns), float(rt.gamma_star_ns)
    F_bg = float(rt.Gamma_bg_ns) / G0
    L_spec_old = float(rt.L_spec) if rt.L_spec > 0.0 else float(rt.L)
    F_P = float(rt.F_P_eff) / L_spec_old
    w_dot = h * (float(rt.Gamma_bg_ns) + k + gs + P)
    L = float(cavity_transmission(float(rt.detuning_ueV), w_dot, float(rt.kappa_ns) * h))
    L_spec = L
    if rt.ph_model is not None:                  # r4 review A: the pumped dot width enters the sideband correlator, recompute
        from .observables import cavity_sideband_parts
        Z, t_sb, sb = cavity_sideband_parts(rt.ph_model, float(rt.T_K), float(rt.kappa_ns) * h * 1e-3,
                                            float(rt.detuning_ueV) * 1e-3, w_dot * 1e-3)
        L_spec = (Z * L + t_sb) / (Z + sb)
    FPL = F_P * L_spec
    Gamma = G0 * (F_bg + FPL)
    beta = (float(rt.beta0) * F_bg + FPL) / (F_bg + FPL)
    xx = {}
    if rt.Gamma_XX_ns is not None:               # the XX line width also carries P and the pumped final-state Gamma
        ratio = float(rt.gamma_xx_ratio)
        w_XX = h * (ratio * (float(rt.Gamma_bg_ns) + k) + (Gamma + k) + gs) + h * P
        L_XX = _xx_overlap(float(rt.detuning_XX_ueV), w_XX, float(rt.kappa_ns) * h, rt.ph_model, rt.T_K)
        xx = {"L_XX": L_XX, "Gamma_XX_ns": (ratio * G0) * (F_bg + F_P * L_XX)}
    return _dc_replace(rt, Gamma_ns=Gamma, L=L, L_spec=L_spec, L_ph=(L_spec / L if L > 0.0 else 1.0),
                       F_P_eff=FPL, beta=beta, dot_linewidth_ueV=w_dot,
                       linewidth_ueV=h * (Gamma + k + gs + P), **xx,
                       notes=tuple(rt.notes) + (f"cw pump P = {P:.4g}/ns added to the dot line width seen by the cavity (L = {L:.4g})",))


def combine(em: EmitterModel, sr: StructureResponse, T_K: float) -> RatesEx:
    """EmitterModel x StructureResponse -> Purcell-modified rates (module doc)."""
    G0 = float(em.gamma0_ns)
    F_bg = float(sr.F_bg)
    F_P = float(sr.F_P)
    gs = float(em.gamma_star_ns)
    k = float(em.k_nr_ns)
    h = lb.HBAR_MEV_NS * 1e3                      # ueV ns

    has_cav = sr.kappa_meV is not None and sr.kappa_meV > 0.0
    kappa_ueV = float(sr.kappa_meV) * 1e3 if has_cav else None
    if sr.E_mode_meV is not None:
        detuning_ueV = (float(em.E_X_meV) - float(sr.E_mode_meV)) * 1e3
    else:
        detuning_ueV = 0.0

    w_dot = h * (G0 * F_bg + k + gs)              # dot line width without the Purcell channel [DR]
    if has_cav:
        L = float(cavity_transmission(detuning_ueV, w_dot, kappa_ueV))
    else:
        L = 1.0

    # r4-cavity A + r4 review A: the cavity channel sees the phonon-dressed emission spectrum (ZPL + LA sideband), not the ZPL
    # alone: Gamma_cav = Gamma0 F_P L_spec, L_spec = (Z L + t_sb)/(Z + sb) (observables.cavity_sideband_parts; kappa << E_c gives
    # Z L, kappa >> E_c gives 1). Applied only to a COMPUTED / simulated F_P (StructureResponse.F_P_source); an entered
    # g or lifetime-derived F_P already contains the phonon renormalisation. The sideband share decays through F_bg (unfiltered).
    L_spec = L
    ph_model = None
    if (has_cav and em.phonon is not None and getattr(sr, "F_P_source", "measured") in ("computed", "simulated")
            and sr.E_mode_meV is not None):
        from .observables import cavity_sideband_parts
        Z_, t_sb_, sb_ = cavity_sideband_parts(em.phonon, float(T_K), float(sr.kappa_meV), detuning_ueV * 1e-3, w_dot * 1e-3)
        L_spec = (Z_ * L + t_sb_) / (Z_ + sb_)
        ph_model = em.phonon
    L_ph = L_spec / L if (L > 0.0 and ph_model is not None) else 1.0
    FPL = F_P * L_spec
    Gamma = G0 * (F_bg + FPL)
    beta = (float(sr.beta0) * F_bg + FPL) / (F_bg + FPL)
    Gamma_bg = G0 * F_bg

    # wg-hom-electrical: biexciton radiative rate through the same structure (module doc)
    ratio = float(em.gamma_xx_ratio)
    det_XX_ueV = detuning_ueV + 1e3 * float(em.delta_xx_meV)          # XX line minus mode; delta_xx_meV = -E_b
    if has_cav:
        w_XX_ueV = h * (ratio * (G0 * F_bg + k) + (Gamma + k) + gs)
        L_XX = _xx_overlap(det_XX_ueV, w_XX_ueV, kappa_ueV, ph_model, T_K)
    else:
        L_XX = 1.0
    Gamma_XX = (ratio * G0) * (F_bg + F_P * L_XX)                       # this operation order: exact when F_bg = 1, F_P = 0

    kappa_ns = float(lb.mev_to_rate(sr.kappa_meV)) if has_cav else None
    if sr.g_meV is not None:
        g_ns = float(lb.mev_to_rate(sr.g_meV))
    elif has_cav and F_P > 0.0 and G0 > 0.0:
        g_ns = math.sqrt(F_P * kappa_ns * G0 / 4.0)          # F_P = 4 g^2/(kappa Gamma0) [DR]
    else:
        g_ns = 0.0

    notes = [f"gamma* convention: {GAMMA_STAR_CONVENTION}"]
    if F_bg + F_P * L_XX != 1.0:
        where = (f"L_XX = {L_XX:.4g} (XX line {det_XX_ueV * 1e-3:+.3g} meV from the mode; F_P taken at the X wavelength)"
                 if has_cav else "L_XX = 1 (broadband)")
        notes.append(f"biexciton radiative rate: Gamma_XX = ratio Gamma0 (F_bg + F_P L_XX) with {where} [A]")
    if L_ph != 1.0:
        notes.append(f"phonon-dressed cavity channel: Gamma_cav = Gamma0 F_P L_spec with L_spec = (Z L + t_sb)/(Z + sb) = {L_spec:.4g} "
                     f"(L_spec/L = {L_ph:.4g}; computed F_P is the ZPL-only cavity number; the sideband share decays through F_bg) [DR]")
    regime = "weak"
    jc = False
    if has_cav and g_ns > 0.0:
        crit = (kappa_ns + Gamma_bg + k + gs) / 4.0
        if g_ns > crit:
            regime = "strong"
            notes.append(f"strong coupling: g = {g_ns:.4g}/ns > (kappa + Gamma_bg + k_nr + gamma*)/4 = {crit:.4g}/ns")
        jc = 4.0 * g_ns / kappa_ns > 0.5
        if jc:
            notes.append(f"4g/kappa = {4.0 * g_ns / kappa_ns:.3g} > 0.5: adiabatic elimination (Purcell) "
                         "is unreliable, use the jc solver for lifetimes and coherent pulses")
    cav_minus_dot = (-detuning_ueV * 1e-3) / lb.HBAR_MEV_NS
    return RatesEx(Gamma_ns=Gamma, gamma_star_ns=gs, k_nr_ns=k, L=L, F_P_eff=FPL, beta=beta,
                   regime=regime, notes=tuple(notes), jc_recommended=bool(jc), g_ns=g_ns,
                   kappa_ns=kappa_ns, detuning_ueV=detuning_ueV, cav_minus_dot_ns=cav_minus_dot,
                   Gamma_bg_ns=Gamma_bg, Gamma0_ns=G0, linewidth_ueV=h * (Gamma + k + gs),
                   dot_linewidth_ueV=w_dot, beta0=float(sr.beta0), L_ph=L_ph, L_spec=L_spec,
                   ph_model=ph_model, T_K=float(T_K), Gamma_XX_ns=Gamma_XX, L_XX=L_XX,
                   detuning_XX_ueV=det_XX_ueV, gamma_xx_ratio=ratio)
