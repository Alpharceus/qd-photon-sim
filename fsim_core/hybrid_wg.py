"""Quantum dot in a III-V nanobeam transferred to an on-chip SiN, thin-film-LN or LN-on-SiN waveguide.

Pure functions for the physics brief .workers/wg/physics-brief.md sections 2 (quantum model), 3 (the "mixture" as a
geometry-defined mode share), 4 (electro-optics, report only) and 5 (coupling on / off). Every number the chain reports
is either computed by fsim_core.modesolver from the geometry, or entered with its own provenance tag by the caller.

Chain (brief 2.2-2.6):
  F_wg   = (3/(4 pi)) (lambda/n)^2 (n_g/n) / A_eff x pos_factor    waveguide.beta_factor (Lecamp, Lalanne & Hugonin,
           PRL 99, 023902 (2007)) with the III-V-section FROZEN-INDEX n_g (waveguide dispersion only, see F_wg) and the
           energy-normalised A_eff from the solver [DR]; n is the III-V host index of the dot (em.n_host) and A_eff is
           evaluated with eps_dot = n_host^2, so F_wg does not depend on the local index, as in phc_waveguide (physics
           check .workers/wg/physics-check-hybrid.md findings 1 and 3). F_wg is the TWO-direction total.
  beta   = F_wg / (F_bg + F_wg);  beta_R = f_dir beta                 F_bg entered [E], class default F_BG_DEFAULT = 0.3
           (needs a 3D dipole calculation, brief 0.4; see F_BG_SOURCE)
  eta_chip_out = f_dir x eta_t x eta_prop x eta_coupler_out          Loudon vacuum-port beam splitters (Loudon, The
           Quantum Theory of Light, 3rd ed.; Barnett, Jeffers, Gatti & Loudon, PRA 57, 2134 (1998)); linear loss changes
           brightness only, never g2 or the overlap I (brief 2.6) [DR].

Geometry (cross-section frame of modesolver: x lateral, y vertical, z propagation; y = 0 is the top of the buried oxide):
  sin        SiN strip w_sin x t_sin on SiO2.
  ln_on_sin  SiN strip planarised in SiO2, an oxide gap t_gap, then a LN film t_ln (rib of width w_ln and height
             ln_etch on a slab of t_ln - ln_etch; ln_etch = 0 is an unetched film); t_ln = 0 is exactly the sin section.
  tfln       LN film t_ln on SiO2 (rib w_ln x ln_etch on a t_ln - ln_etch slab); no SiN.
  The III-V beam (GaAs or InP, w_b x t_b) sits directly on the top surface at x = 0 (bonded / transfer-printed) [A].
Electro-optics (physics check finding 5): two LN numbers are reported. Gamma_LN_E2 = int_LN |E|^2 / int |E|^2 is Churaev
2023's "mode participation factor" (for comparison with papers); Gamma_LN_EO = (n_g,frozen / n_LN) x int_LN eps_cc |e_c|^2
/ int eps |e|^2 is the first-order electro-optic overlap used in V_pi L (may exceed 1). V_pi L is computed with xi_rf = 1
(uniform RF field over the LN) and is a LOWER BOUND, "V_pi L >= ...": with Churaev's own Gamma the formula is 8-10 % below
their measured 8.8 and 6 V cm.
Ignored and said so [A]: taper / section reflections (weak Fabry-Perot, brief 8.8), group-velocity dispersion over mm
(brief 2.6), TE-TM hybridisation (warned when the TM n_eff is close, brief 8.7), LN photorefraction / cryogenic r33
(brief 8.10: V_pi L is a room-temperature report).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import chip_materials, modesolver, waveguide

PLATFORMS = ("sin", "tfln", "ln_on_sin")
BEAM_MATERIALS = ("GaAs", "InP")

# [unverified] r33 of congruent LiNbO3 at room temperature, ~31 pm/V (Weis & Gaylord, Appl. Phys. A 37, 191 (1985), as
# recalled by the physics brief section 4; clamped vs unclamped not yet checked against the paper).
R33_PM_V = 31.0
R33_SOURCE = ("[unverified] r33 ~ 31 pm/V, Weis & Gaylord, Appl. Phys. A 37, 191 (1985) (clamped vs unclamped not "
              "checked); room temperature")

# [E] class value of the leak into non-guided modes for a dot in a sub-wavelength III-V beam on a chip guide (physics check
# finding 2). F_bg = 1 is the bulk value; a high-index beam screens the radiation modes. Not computed (needs a 3D dipole
# calculation); entered and user-editable.
F_BG_DEFAULT = 0.3
F_BG_RANGE = (0.15, 0.5)
F_BG_SOURCE = ("[E] class value 0.3 (range 0.15-0.5) pending a 3D dipole calculation: Davanco et al., Nat. Commun. 8, 889 "
               "(2017): 'For GaAs widths between 300 nm and 400 nm, 0.37 > beta > 0.35 ... (0.74 > 2beta > 0.70 total)' "
               "(text l. 306-309), i.e. F_wg/F_bg = 2.3-2.8, so F_bg ~ 0.25-0.3 at F_wg ~ 0.64; Lodahl, "
               "Mahmoodian & Stobbe, Rev. Mod. Phys. 87, 347 (2015) sec. VI.B.2: in a wavelength-scale nanowire 'the "
               "spontaneous emission to radiation modes can be strongly suppressed', 'an inhibition factor of 16 was "
               "measured on narrow nanowires' (arXiv text l. 3828-3839); Aghaeimeibodi et al., Appl. Phys. Lett. 113, 221102 (2018) 'dot -> InP "
               "85 %' with a back mirror is consistent with F_bg 0.2-0.3")


@dataclass(frozen=True)
class ChipGeom:
    platform: str = "sin"
    w_sin_nm: float = 800.0
    t_sin_nm: float = 250.0
    t_ln_nm: float = 0.0
    ln_etch_nm: float = 0.0
    w_ln_nm: float = 1200.0
    t_gap_nm: float = 100.0
    cut: str = "x"
    cladding: str = "SiO2"
    dn_sin: float = 0.0             # additive SiN index offset (PECVD / Si-rich vs the LPCVD Luke 2015 fit) [A]
    margin_x_nm: float = 0.0        # lateral / vertical window margins; 0 = margin_nm(lambda). Set by fit_margins from the
    margin_y_nm: float = 0.0        # computed evanescent decay (5 decay lengths), never by the user [DR]


@dataclass(frozen=True)
class BeamGeom:
    material: str = "GaAs"
    w_nm: float = 500.0
    t_nm: float = 200.0


def margin_nm(lambda_nm):
    """Minimum window margin around the guides: max(800 nm, 1.2 lambda) [A]. fit_margins enlarges it to MARGIN_DECAYS
    evanescent decay lengths when a weakly guided mode (e.g. an unetched LN film, whose lateral cladding is the film's own
    slab mode) needs more."""
    return max(800.0, 1.2 * float(lambda_nm))


MARGIN_DECAYS = 5.0     # [A] window margin >= 5 / (k0 sqrt(n_eff^2 - n_clad^2)): field amplitude e^-5 ~ 7e-3 at the wall


def _validate(chip: ChipGeom, beam: BeamGeom):
    """Raise ValueError for an input error (unknown enum, negative or inconsistent dimension); a geometry that is valid
    input but guides no mode fails later, in the mode solve."""
    if chip.platform not in PLATFORMS:
        raise ValueError(f"platform must be one of {PLATFORMS}, got {chip.platform!r}")
    if beam.material not in BEAM_MATERIALS:
        raise ValueError(f"beam material must be one of {BEAM_MATERIALS}, got {beam.material!r}")
    if chip.cladding not in ("SiO2", "air"):
        raise ValueError("cladding must be SiO2 or air")
    if chip.cut not in chip_materials.LN_CUTS:
        raise ValueError(f"LN cut must be one of {chip_materials.LN_CUTS}, got {chip.cut!r}")
    for k in ("w_sin_nm", "t_sin_nm", "t_ln_nm", "ln_etch_nm", "w_ln_nm", "t_gap_nm", "margin_x_nm", "margin_y_nm"):
        if not getattr(chip, k) >= 0:
            raise ValueError(f"{k} must be >= 0")
    if chip.platform == "tfln" and chip.t_ln_nm <= 0:
        raise ValueError("tfln needs t_ln_nm > 0")
    if chip.ln_etch_nm > chip.t_ln_nm:
        raise ValueError(f"ln_etch_nm ({chip.ln_etch_nm:g}) cannot exceed t_ln_nm ({chip.t_ln_nm:g})")
    if chip.platform == "tfln" and chip.ln_etch_nm <= 0:
        raise ValueError("tfln needs a rib (ln_etch_nm > 0): an unetched LN film has no lateral guide")
    if chip.platform in ("sin", "ln_on_sin") and (chip.w_sin_nm <= 0 or chip.t_sin_nm <= 0):
        raise ValueError("sin / ln_on_sin need a SiN strip (w_sin_nm, t_sin_nm > 0)")
    if beam.w_nm <= 0 or beam.t_nm <= 0:
        raise ValueError("beam width and thickness must be > 0")
    if not abs(chip.dn_sin) <= 0.5:
        raise ValueError("dn_sin must be within +/- 0.5")


def chip_rects(chip: ChipGeom):
    """(rects, y_top): the chip layers painted in order, and the y of the surface the III-V beam sits on."""
    big = 1e6
    rects = [modesolver.Rect("SiO2", -big, big, -big, 0.0, "box")]
    ln_tok = f"LN:{chip.cut}"
    y = 0.0
    has_ln = chip.platform == "tfln" or (chip.platform == "ln_on_sin" and chip.t_ln_nm > 0)
    if chip.platform in ("sin", "ln_on_sin"):
        if has_ln:                                   # planarised SiO2 around the strip and the bonding gap
            rects.append(modesolver.Rect("SiO2", -big, big, 0.0, chip.t_sin_nm + chip.t_gap_nm, "ox"))
        rects.append(modesolver.Rect(chip_materials.offset_token("Si3N4", chip.dn_sin), -chip.w_sin_nm / 2, chip.w_sin_nm / 2, 0.0, chip.t_sin_nm, "sin"))
        y = chip.t_sin_nm + (chip.t_gap_nm if has_ln else 0.0)
    if has_ln:
        slab = chip.t_ln_nm - chip.ln_etch_nm
        if slab > 0:
            rects.append(modesolver.Rect(ln_tok, -big, big, y, y + slab, "ln"))
        if chip.ln_etch_nm > 0:
            rects.append(modesolver.Rect(ln_tok, -chip.w_ln_nm / 2, chip.w_ln_nm / 2, y + slab, y + chip.t_ln_nm, "ln"))
        y += chip.t_ln_nm
    return rects, y


def window(chip: ChipGeom, beam: BeamGeom, lambda_nm):
    """Common window of the chip and composite sections (same grid, so overlaps are direct sums)."""
    _, y_top = chip_rects(chip)
    m = margin_nm(lambda_nm)
    mx, my = max(m, float(chip.margin_x_nm)), max(m, float(chip.margin_y_nm))
    widths = [beam.w_nm]
    if chip.platform != "tfln":
        widths.append(chip.w_sin_nm)
    if (chip.platform == "tfln" or chip.t_ln_nm > 0) and chip.platform != "sin" and chip.ln_etch_nm > 0:
        widths.append(chip.w_ln_nm)
    half = max(widths) / 2 + mx
    return (-half, half, -my, y_top + beam.t_nm + my)


def section(chip: ChipGeom, beam: BeamGeom, lambda_nm, with_beam=True, beam_w_nm=None, win_lambda_nm=None):
    """modesolver.CrossSection of the chip (with_beam False) or of the III-V beam on the chip (width beam_w_nm,
    default the nominal beam width); with_beam="isolated" keeps only the buried oxide and the beam (the uncoupled III-V
    guide used to locate the phase-matching width). The window always follows the nominal geometry and win_lambda_nm (default
    lambda_nm), so the n_g finite difference keeps one window and one grid at lambda +/- h."""
    _validate(chip, beam)
    rects, y_top = chip_rects(chip)
    if with_beam == "isolated":                      # uncoupled III-V reference: chip cores replaced by cladding [A]
        rects = rects[:1]
    if with_beam:
        w = beam.w_nm if beam_w_nm is None else float(beam_w_nm)
        if w > 0:
            rects.append(modesolver.Rect(beam.material, -w / 2, w / 2, y_top, y_top + beam.t_nm, "beam"))
    bg = "SiO2" if chip.cladding == "SiO2" else "air"
    return modesolver.CrossSection(tuple(rects), bg, window(chip, beam, win_lambda_nm or lambda_nm))


def ln_index_seen(chip: ChipGeom, pol, lambda_nm):
    return chip_materials.n("LN", lambda_nm, chip_materials.ln_axis(chip.cut, pol))


# --------------------------------------------------------------------------
# Cached mode solves
# --------------------------------------------------------------------------
@lru_cache(maxsize=96)
def _mode(chip, beam, lambda_nm, pol, res_nm, with_beam, beam_w_nm=None, n_modes=4, win_lambda_nm=None, mat_lambda_nm=None):
    sec = section(chip, beam, lambda_nm, with_beam, beam_w_nm, win_lambda_nm)
    return modesolver.solve(sec, lambda_nm, pol, n_modes=n_modes, res_nm=res_nm, mat_lambda_nm=mat_lambda_nm)


def _fund(chip, beam, lambda_nm, pol, res_nm, with_beam, beam_w_nm=None, rank=0, win_lambda_nm=None, mat_lambda_nm=None):
    """rank-th x-even guided mode (0 = fundamental); mat_lambda_nm freezes the material indices at that wavelength."""
    win = float(win_lambda_nm or lambda_nm)
    mat = None if mat_lambda_nm is None or float(mat_lambda_nm) == float(lambda_nm) else float(mat_lambda_nm)
    modes, info = _mode(chip, beam, float(lambda_nm), pol, res_nm, with_beam, beam_w_nm, 6 if rank else 4, win, mat)
    even = [m for m in modes if not np.isfinite(m.parity) or m.parity > 0]
    if len(even) <= rank:
        raise ValueError(f"fewer than {rank + 1} guided x-even {pol} modes at {lambda_nm:g} nm "
                         f"({'composite' if with_beam else 'chip'} section)")
    return even[rank], info


@lru_cache(maxsize=48)
def _ng(chip, beam, lambda_nm, pol, res_nm, with_beam, h_nm=5.0, frozen=False):
    """(n_g, how) = n_eff - lambda dn_eff/dlambda by a central difference of half-width h_nm on one window and grid.

    frozen=False: materials re-evaluated at lambda +/- h (the true, material-dispersive group index; propagation and time
    of flight only). frozen=True: every material index held at its value at lambda, so only the waveguide dispersion
    enters: the n_g that belongs with the non-dispersive energy normalisation of A_eff (see F_wg) [DR]. The frozen form
    also takes no derivative of the piecewise-linear III-V tables (physics check finding 1)."""
    lam = float(lambda_nm)
    mat = lam if frozen else None

    def ne(l_):
        return _fund(chip, beam, l_, pol, res_nm, with_beam, win_lambda_nm=lam, mat_lambda_nm=mat)[0].n_eff
    n0 = ne(lam)
    try:
        dn, how = (ne(lam + h_nm) - ne(lam - h_nm)) / (2 * h_nm), "central"
    except ValueError:
        try:
            dn, how = (ne(lam + h_nm) - n0) / h_nm, "forward"
        except ValueError:
            dn, how = (n0 - ne(lam - h_nm)) / h_nm, "backward"
    return float(n0 - lam * dn), how


def default_res(lambda_nm):
    return float(lambda_nm) / modesolver.DEFAULT_RES_FRACTION


def _decay_margins(m, info, lambda_nm):
    """(x, y) margins of MARGIN_DECAYS decay lengths 1/(k0 sqrt(n_eff^2 - n_clad^2)) of mode m, with the lateral and
    vertical guidance thresholds of the window (modesolver.cladding_indices) [DR]."""
    k0 = 2.0 * math.pi / float(lambda_nm)

    def need(nc):
        d = m.n_eff ** 2 - float(nc) ** 2
        return MARGIN_DECAYS / (k0 * math.sqrt(d)) if d > 0 else math.inf
    return need(info["n_clad_cols"]), need(info["n_clad_rows"])


@lru_cache(maxsize=48)
def fit_margins(chip: ChipGeom, beam: BeamGeom, lambda_nm, pol="TE", res_nm=None):
    """(chip, notes): `chip` with window margins of at least MARGIN_DECAYS evanescent decay lengths of both the chip-section
    and the composite-section fundamentals, so their tails are not clipped by the Dirichlet walls (review finding 4).
    The first solve uses the margin_nm default; when a mode needs more, the margins are enlarged (x 1.25, 50 nm steps) and
    the sections re-solved (up to 3 passes). The chip and composite sections share one window (direct overlaps). A margin
    that would push the grid past modesolver.MAX_UNKNOWNS is not applied and a note says so."""
    lam = float(lambda_nm)
    res = res_nm or default_res(lam)
    notes = []
    for _ in range(3):
        need_x = need_y = 0.0
        for wb in (False, True):
            m, info = _fund(chip, beam, lam, pol, res, wb)
            nx_, ny_ = _decay_margins(m, info, lam)
            need_x, need_y = max(need_x, nx_), max(need_y, ny_)
        base = margin_nm(lam)
        cur_x, cur_y = max(base, chip.margin_x_nm), max(base, chip.margin_y_nm)
        if need_x <= cur_x and need_y <= cur_y:
            return chip, tuple(notes)
        if not (math.isfinite(need_x) and math.isfinite(need_y)):
            notes.append("a fundamental mode sits at its cladding threshold: no finite window holds its tail [A]")
            return chip, tuple(notes)
        new_x = cur_x if need_x <= cur_x else 50.0 * math.ceil(1.25 * need_x / 50.0)
        new_y = cur_y if need_y <= cur_y else 50.0 * math.ceil(1.25 * need_y / 50.0)
        trial = replace(chip, margin_x_nm=new_x, margin_y_nm=new_y)
        nx, ny = modesolver.grid_size(section(trial, beam, lam), lam, res)
        if nx * ny > modesolver.MAX_UNKNOWNS:
            notes.append(f"the evanescent tail needs a window margin of {need_x:.0f} x {need_y:.0f} nm (lateral x vertical, "
                         f"{MARGIN_DECAYS:g} decay lengths) but that grid exceeds {modesolver.MAX_UNKNOWNS} unknowns: kept "
                         f"{cur_x:.0f} x {cur_y:.0f} nm, the weakly guided mode's tail is clipped [A]")
            return chip, tuple(notes)
        notes = [f"window margin enlarged to {new_x:.0f} nm lateral x {new_y:.0f} nm vertical ({MARGIN_DECAYS:g} "
                 f"evanescent decay lengths of the weakest-guided fundamental; default {base:.0f} nm) [DR]"]
        chip = trial
    return chip, tuple(notes)


# --------------------------------------------------------------------------
# Section results
# --------------------------------------------------------------------------
def iiiv_section_mode(chip: ChipGeom, beam: BeamGeom, lambda_nm, pol="TE", res_nm=None, dipole=(1.0, 0.0, 0.0),
                      n_host=None):
    """III-V beam on its real substrate (brief pitfall 3): fundamental x-even supermode at full beam width.

    n_g is the FROZEN-INDEX group index (the one F_wg needs, see F_wg); n_g_material_dispersive is the true group index
    (propagation / time of flight only). A_eff uses eps_dot = n_host^2 when n_host is given (physics check finding 3),
    else the grid eps at the dot.
    Returns {n_eff, n_g, n_g_method, n_g_material_dispersive, A_eff_um2 (at the beam centre for `dipole`), beam_fraction,
    mode_count, n_clad, dot_xy_nm, eps_dot, eps_dot_grid, ez_fraction}. The window margins come from fit_margins."""
    res = res_nm or default_res(lambda_nm)
    chip = fit_margins(chip, beam, float(lambda_nm), pol, res)[0]
    m, info = _fund(chip, beam, float(lambda_nm), pol, res, True)
    n_g, how = _ng(chip, beam, float(lambda_nm), pol, res, True, frozen=True)
    n_g_disp, _ = _ng(chip, beam, float(lambda_nm), pol, res, True)
    _, y_top = chip_rects(chip)
    xd, yd = 0.0, y_top + 0.5 * beam.t_nm
    eps_grid = m.field_at(xd, yd)[2]
    eps_dot = float(n_host) ** 2 if n_host else eps_grid
    A = m.A_eff_um2(xd, yd, dipole, eps_dot=eps_dot)
    return {"n_eff": m.n_eff, "n_g": n_g, "n_g_method": how, "n_g_material_dispersive": n_g_disp, "A_eff_um2": float(A),
            "beam_fraction": m.energy_fraction("beam"), "mode_count": info["mode_count"], "n_clad": info["n_clad"],
            "dot_xy_nm": (xd, yd), "eps_dot": eps_dot, "eps_dot_grid": eps_grid, "ez_fraction":
            float(np.sum(m.grid.ezz * m.e_z ** 2) * m.grid.dx * m.grid.dy / m.energy())}


def chip_section_mode(chip: ChipGeom, beam: BeamGeom, lambda_nm, pol="TE", res_nm=None, check_tm=True):
    """Chip cross-section mode (no III-V): n_eff, n_g (true, material-dispersive: propagation / time of flight),
    n_g_frozen, the two LN shares (physics check finding 5), guided mode count, TM n_eff.

    Gamma_LN_E2 = int_LN |e|^2 / int |e|^2 (all components, no eps weight): Churaev et al., Nat. Commun. 14, 3499 (2023)
      'mode participation factor' Gamma = int_LiNbO3 |E|^2 dS / int_Omega |E|^2 dS (refs/churaev2023.txt l. 229-236) [V
      definition]; for comparison with papers.
    Gamma_LN_EO = (n_g,frozen / n_LN) x int_LN eps_cc |e_c|^2 / int eps|e|^2 [DR]: first-order perturbation with
      delta eps_cc = 2 n_LN delta n_LN on the LN c axis only; delta omega/omega = -(1/2) int delta eps |e|^2 / int eps|e|^2
      and delta beta = -delta omega / v_g give delta n_eff = Gamma_LN_EO delta n_LN. e_c is the dominant transverse field
      (the c axis for x-cut TE and z-cut TM, where r33 applies; for the other two orientations it is the field the quoted
      n_LN refers to). n_g is the frozen-index one because the energy integral is the non-dispersive one (finding 1).
      This is the factor in V_pi L and may exceed 1.
    The window margins come from fit_margins (review finding 4: a weakly guided LN film mode needs a wider window)."""
    res = res_nm or default_res(lambda_nm)
    lam = float(lambda_nm)
    chip = fit_margins(chip, beam, lam, pol, res)[0]
    m, info = _fund(chip, beam, lam, pol, res, False)
    n_g, how = _ng(chip, beam, lam, pol, res, False)
    frac_ln = m.energy_fraction("ln")
    has_ln = frac_ln > 0
    n_ln = ln_index_seen(chip, pol, lam) if has_ln else float("nan")
    if has_ln:
        n_g_fr, _ = _ng(chip, beam, lam, pol, res, False, frozen=True)
        g_e2 = m.field_fraction("ln")
        g_eo = (n_g_fr / n_ln) * m.energy_in_t(m.grid.masks["ln"]) / m.energy()
    else:
        n_g_fr, g_e2, g_eo = float("nan"), 0.0, 0.0
    out = {"n_eff": m.n_eff, "n_g": n_g, "n_g_method": how, "n_g_frozen": n_g_fr, "Gamma_LN_E2": float(g_e2),
           "Gamma_LN_EO": float(g_eo), "ln_energy_fraction": frac_ln,
           "sin_energy_fraction": m.energy_fraction("sin"), "mode_count": info["mode_count"],
           "mode_count_capped": info["mode_count_capped"], "n_clad": info["n_clad"], "n_LN_seen": n_ln,
           "n_eff_other_pol": None, "hybridisation_warning": None}
    if check_tm:
        other = "TM" if pol == "TE" else "TE"
        try:
            mo, _ = _fund(chip, beam, lam, other, res, False)
            out["n_eff_other_pol"] = mo.n_eff
            if abs(mo.n_eff - m.n_eff) < 0.01:
                out["hybridisation_warning"] = (f"{other}0 n_eff {mo.n_eff:.4f} is within 0.01 of {pol}0 {m.n_eff:.4f}: a "
                                                "TE-TM crossing the semi-vectorial solver cannot see may hybridise the "
                                                "mode")
        except ValueError:
            pass
    return out


# --------------------------------------------------------------------------
# Emitter-side numbers (brief 2.2, 2.3)
# --------------------------------------------------------------------------
def F_wg(A_eff_um2, lambda_nm, n_host, n_g, pos_factor=1.0):
    """Two-direction guided-mode rate / Gamma0: exactly waveguide.beta_factor (Lecamp 2007) [DR].

    n_g MUST be the frozen-index group index (physics check finding 1) [DR]. Derivation: Gamma_wg = 2 pi |g|^2 is fixed by
    the field at the dot per unit guided power, Gamma_wg ~ |e(r_d)|^2 / P, and P = v_g W for a lossless guided mode (W the
    energy per length). Two consistent pairs exist:
      (a) W_nd = int eps |e|^2 (the solver's non-dispersive energy, the one in A_eff) with v_g at FROZEN material indices:
          for the eigenproblem with omega-independent eps, P = v_g,frozen W_nd (Hellmann-Feynman; exact for the full
          Maxwell eigenproblem, to the semi-vectorial approximation here);
      (b) the dispersive energy W_d = (1/2) int [eps + d(omega eps)/d omega] |e|^2 with the true v_g.
    Both give the same P. Mixing the true n_g with W_nd overcounts by W_d / W_nd = 1 + sum_i f_i (n_g,mat,i / n_i - 1)
    (f_i the energy fraction in material i): +17 % for a GaAs-on-SiN section at 930 nm. Bulk check: in a homogeneous
    dispersive medium the rate scales as n, not n_g. This module uses (a), hybrid_wg._ng(..., frozen=True); the true
    n_g is reported separately as n_g_material_dispersive (propagation / time of flight only)."""
    return waveguide.beta_factor(A_eff_um2, lambda_nm, n_host, n_g, pos_factor)[0]


def beta(F_wg_, F_bg):
    """beta = F_wg / (F_bg + F_wg) (brief 2.2) [DR]."""
    den = F_bg + F_wg_
    return float(F_wg_ / den) if den > 0 else 0.0


def f_dir(mode="symmetric", mirror_R=0.0, phase_ok=True, D=0.0):
    """(f_dir, rate_factor): forward fraction of the GUIDED emission and the factor on F_wg (brief 2.3) [DR].

    symmetric: linear dipole in a mirror-symmetric guide, (1/2, 1).
    mirror: back mirror of power reflectivity R = |r|^2. On an antinode (phase_ok) the guided LDOS is x (1 + |r|) and the
      forward output is (1/2)|1 + r|^2 of the bare one-way rate, so f_dir = (1 + |r|)/2 (the remainder 1 - R leaks
      through the mirror); the same logic as structures.nanowire_mirror (Munsch, PRL 110, 177402 (2013), Eq. 1).
      Unknown phase: incoherent power return, rate unchanged, f_dir = (1 + R)/2 [A].
    chiral: entered directionality D = (Gamma_R - Gamma_L)/(Gamma_R + Gamma_L) in [-1, 1], f_dir = (1 + D)/2 (Lodahl et
      al., Nature 541, 473 (2017)); needs circular transitions; rate unchanged."""
    if mode == "symmetric":
        return 0.5, 1.0
    if mode == "mirror":
        if not 0.0 <= mirror_R <= 1.0:
            raise ValueError("mirror_R must be in [0, 1]")
        if phase_ok:
            r = math.sqrt(mirror_R)
            return 0.5 * (1.0 + r), 1.0 + r
        return 0.5 * (1.0 + mirror_R), 1.0
    if mode == "chiral":
        if not -1.0 <= D <= 1.0:
            raise ValueError("chiral D must be in [-1, 1]")
        return 0.5 * (1.0 + D), 1.0
    raise ValueError(f"f_dir mode must be symmetric | mirror | chiral, got {mode!r}")


# --------------------------------------------------------------------------
# Transfer III-V -> chip (brief 2.5)
# --------------------------------------------------------------------------
def landau_zener(kappa, dbeta_dz):
    """Adiabatic-following probability 1 - exp(-2 pi kappa^2 / |d Delta beta/dz|) [DR] (2 kappa = minimum supermode
    splitting). dbeta_dz = inf (zero-length taper) gives 0; 0 (infinitely slow) gives 1."""
    if dbeta_dz == 0:
        return 1.0
    if not math.isfinite(dbeta_dz):
        return 0.0
    return float(-math.expm1(-2.0 * math.pi * kappa * kappa / abs(dbeta_dz)))


def lz_unitary(P_ad, phase=0.0):
    """Two-mode (adiabatic-basis) unitary of the taper: |U00|^2 = P_ad stays in the followed supermode."""
    a, b = math.sqrt(P_ad), math.sqrt(max(0.0, 1.0 - P_ad))
    e = cmath.exp(1j * phase)
    return np.array([[a, -b * e.conjugate()], [b * e, a]], dtype=complex)


def cmt_unitary(dbeta_start, dbeta_end, kappa, L, n_steps=4000):
    """Coupled-mode transfer matrix of d/dz a = -i [[dB/2, k], [k, -dB/2]] a with dB swept linearly from dbeta_start to
    dbeta_end over L (common phase dropped) [DR]; product of exact 2x2 step exponentials, so unitary to round-off."""
    U = np.eye(2, dtype=complex)
    if L <= 0:
        return U
    dz = L / n_steps
    for k in range(n_steps):
        db = dbeta_start + (dbeta_end - dbeta_start) * (k + 0.5) / n_steps
        h = np.array([[0.5 * db, kappa], [kappa, -0.5 * db]])
        w = math.sqrt((0.5 * db) ** 2 + kappa * kappa)
        if w == 0:
            continue
        step = math.cos(w * dz) * np.eye(2) - 1j * math.sin(w * dz) / w * h
        U = step @ U
    return U


def loss_beamsplitter(eta):
    """Loudon vacuum-port beam splitter on (a_in, v): a_out = sqrt(eta) a_in + i sqrt(1 - eta) v [DR]."""
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    t, r = math.sqrt(eta), math.sqrt(1.0 - eta)
    return np.array([[t, 1j * r], [1j * r, t]], dtype=complex)


def unitarity_error(U):
    U = np.asarray(U, dtype=complex)
    return float(np.abs(U.conj().T @ U - np.eye(U.shape[0])).max())


def eta_t_from_overlaps(P_ad, O_follow, O_diabatic):
    """eta_t = P_ad O_follow + (1 - P_ad) O_diabatic: power in each tip supermode times its overlap with the chip mode;
    the cross term carries the unknown Stokes phase and is phase-averaged [A]. Long taper -> O_follow (the brief's
    'multiply by the tip overlap'); fully diabatic passage (P_ad -> 0 at finite length) -> O_diabatic (the light stays in
    the III-V-like state and only its overlap with the chip mode at the tip transfers). The zero-length limit is NOT
    this formula: it is the sudden projection O_sudden (taper_computed, physics check finding 9)."""
    return float(P_ad * O_follow + (1.0 - P_ad) * O_diabatic)


def _even_modes(chip, beam, lam, pol, res, kind, w):
    modes, _ = _mode(chip, beam, lam, pol, res, kind, None if w is None else float(w), 8, lam)
    return [m for m in modes if not np.isfinite(m.parity) or m.parity > 0]


@lru_cache(maxsize=16)
def taper_scan(chip: ChipGeom, beam: BeamGeom, lambda_nm, w_tip_nm, pol="TE", res_nm=None):
    """Supermode gap of the III-V width taper w_beam -> w_tip (brief 2.5), independent of the taper length.

    Crossing (physics check finding 4) [DR]: the uncoupled III-V beam mode (with_beam="isolated": chip cores removed; an
    unguided beam counts at the cladding index) only DETECTS a crossing (its index passes the chip-mode n_eff between tip
    and full width) and seeds the search (brentq, w_c,iso). The crossing itself is located in the COMPOSITE structure:
    w_0 = argmin of the splitting s(w) = |beta_a - beta_b| of the anticrossing pair of composite x-even supermodes (a =
    largest overlap with the chip mode, b = largest overlap with the isolated beam mode among the rest), by bounded
    scalar minimisation over w_c,iso +/- max(30 nm, 0.2 (w_beam - w_tip)); 2 kappa = s(w_0). The sweep rate
    a = d Delta beta/dw comes from a hyperbola fit s^2 = a^2 (w - w_0)^2 + (2 kappa)^2 to the composite splittings 10 and
    20 nm on each side; the larger one-sided slope is used (faster sweep, lower P_ad: the conservative choice) and both
    are reported. The width taper is linear in z [A].
    Tip: O_follow = overlap of the chip mode with the supermode the light follows adiabatically (the chip-like one after
    a crossing, the III-V-like one without); O_diabatic = overlap with the III-V-like supermode at the tip (0 when the
    III-V-like state is no longer guided) [A]. III-V-like / chip-like = largest scalar overlap with the isolated beam mode
    / the chip mode. O_sudden = overlap of the chip mode with the full-width composite fundamental (the mode the dot
    emits into): the zero-length (sudden) limit (physics check finding 9) [DR].

    Cut-off-limited crossing (review finding 2): when one side of the anticrossing has no guided supermode pair within
    20 nm, or the minimum sits at the edge of the search bracket, the minimum gap may be set by a cut-off rather than by
    the coupling: cutoff_limited = True and taper_computed reports lz_valid = False.
    No crossing (review finding 8): the light follows the fundamental x-even supermode, the one adiabatically connected
    to the full-width fundamental the dot emits into (no crossing in the x-even class, so the mode order is preserved);
    O_follow = O_diabatic = its overlap with the chip mode at the tip [DR].
    Tip resolution (review finding 3): a tip narrower than TIP_CELLS grid steps is under-resolved; with the default grid
    the step is refined to w_tip / TIP_CELLS (within modesolver.MAX_UNKNOWNS), otherwise tip_resolved = False and
    taper_computed reports lz_valid = False. The window margins come from fit_margins.

    Returns {crossing, w_cross_nm, w_cross_isolated_nm, kappa_per_nm, dDbeta_dw (1/nm^2), dDbeta_dw_below,
    dDbeta_dw_above, O_follow, O_diabatic, O_sudden, cutoff_limited, tip_resolved, res_nm, notes}."""
    from scipy.optimize import brentq, minimize_scalar
    lam = float(lambda_nm)
    if not 0 < w_tip_nm < beam.w_nm:
        raise ValueError("taper tip width must be in (0, beam width)")
    res = res_nm or default_res(lam)
    chip = fit_margins(chip, beam, lam, pol, res)[0]
    notes = []
    tip_resolved = True
    if w_tip_nm < TIP_CELLS * res:
        fine = float(w_tip_nm) / TIP_CELLS
        nx, ny = modesolver.grid_size(section(chip, beam, lam), lam, fine)
        if res_nm is None and nx * ny <= modesolver.MAX_UNKNOWNS:
            notes.append(f"taper tip {w_tip_nm:g} nm < {TIP_CELLS:g} default grid steps ({res:.3g} nm): the taper scan uses "
                         f"a refined grid step {fine:.3g} nm [A]")
            res = fine
        else:
            tip_resolved = False
            notes.append(f"taper tip {w_tip_nm:g} nm spans fewer than {TIP_CELLS:g} grid steps ({res:.3g} nm) and the grid "
                         + ("was set by the user (res_nm)" if res_nm is not None else
                            f"cannot be refined within {modesolver.MAX_UNKNOWNS} unknowns")
                         + ": the tip supermodes are under-resolved, eta_t is indicative only [A]")
    chip_m = _fund(chip, beam, lam, pol, res, False)[0]

    def beam_mode(w):
        ev = _even_modes(chip, beam, lam, pol, res, "isolated", w)
        return ev[0] if ev else None

    def n_beam(w):
        m = beam_mode(w)
        return m.n_eff if m is not None else _mode(chip, beam, lam, pol, res, "isolated", float(w), 8, lam)[1]["n_clad"]

    # tip supermodes
    tip = _even_modes(chip, beam, lam, pol, res, True, w_tip_nm)
    if not tip:
        raise ValueError("no guided supermode at the taper tip")
    o_chip = [chip_m.overlap(m) for m in tip]
    bm_tip = beam_mode(w_tip_nm)
    o_beam = [bm_tip.overlap(m) for m in tip] if bm_tip is not None else None
    g_tip, g_full = n_beam(w_tip_nm) - chip_m.n_eff, n_beam(beam.w_nm) - chip_m.n_eff
    out = {"n_chip": chip_m.n_eff, "n_beam_tip": g_tip + chip_m.n_eff, "n_beam_full": g_full + chip_m.n_eff}
    i_chip = int(np.argmax(o_chip))
    i_beam = int(np.argmax(o_beam)) if o_beam is not None else None
    out["O_sudden"] = float(chip_m.overlap(_fund(chip, beam, lam, pol, res, True)[0]))
    if g_tip < 0 < g_full:
        wc_iso = float(brentq(lambda w: n_beam(w) - chip_m.n_eff, w_tip_nm, beam.w_nm, xtol=0.5))
        split_cache = {}

        def split(w):
            """Anticrossing-pair splitting (1/nm) at beam width w; None when fewer than two x-even supermodes are guided."""
            w = round(float(w), 3)
            if w not in split_cache:
                sup = _even_modes(chip, beam, lam, pol, res, True, w)
                if len(sup) < 2:
                    split_cache[w] = None
                else:
                    oc = [chip_m.overlap(m) for m in sup]
                    ia = int(np.argmax(oc))
                    rest = [i for i in range(len(sup)) if i != ia]
                    bm = beam_mode(w)
                    ib = (max(rest, key=lambda i: bm.overlap(sup[i])) if bm is not None
                          else max(rest, key=lambda i: oc[i]))
                    split_cache[w] = abs(sup[ia].beta - sup[ib].beta)
            return split_cache[w]

        def split_pen(w):                             # no pair guided: a penalty far above any splitting (1/nm)
            s = split(w)
            return 1.0 if s is None else s

        D = max(30.0, 0.2 * (beam.w_nm - w_tip_nm))
        lo, hi = max(w_tip_nm + 1.0, wc_iso - D), min(beam.w_nm - 1.0, wc_iso + D)
        wc = float(minimize_scalar(split_pen, bounds=(lo, hi), method="bounded", options={"xatol": 0.5}).x)
        s0 = split(wc)
        if s0 is None:
            raise ValueError(f"fewer than two guided supermodes near the crossing (w = {wc:.1f} nm)")
        kappa = 0.5 * s0
        at_edge = wc - lo < 1.0 or hi - wc < 1.0
        if at_edge:
            notes.append(f"the composite splitting minimum sits at the edge of the search bracket {lo:.0f}-{hi:.0f} nm: "
                         "the crossing location is uncertain [A]")
        slopes = {}
        for side, sgn in (("below", -1.0), ("above", 1.0)):
            num = den = 0.0
            for d in (10.0, 20.0):
                w = wc + sgn * d
                if not w_tip_nm < w < beam.w_nm:
                    continue
                s = split(w)
                if s is None:
                    continue
                num += max(s * s - s0 * s0, 0.0) * d * d
                den += d ** 4
            slopes[side] = math.sqrt(num / den) if den > 0 and num > 0 else None
        cand = [x for x in slopes.values() if x]
        if len(cand) < 2:
            notes.append("one side of the anticrossing has no guided supermode pair within 20 nm of the minimum (cut-off): "
                         "the minimum gap may be set by the cut-off and the sweep rate comes from one side only [A]")
        if not cand:
            raise ValueError("could not fit the anticrossing hyperbola (no splitting points around the crossing)")
        cutoff_limited = len(cand) < 2 or at_edge
        dbdw = max(cand)
        O_f = o_chip[i_chip]
        if i_beam is None or i_beam == i_chip:
            O_d = 0.0
            notes.append("the III-V-like state is not guided (or not distinct) at the tip: O_diabatic = 0 [A]")
        else:
            O_d = o_chip[i_beam]
        out.update(crossing=True, w_cross_nm=wc, w_cross_isolated_nm=wc_iso, kappa_per_nm=float(kappa),
                   dDbeta_dw=float(dbdw), dDbeta_dw_below=slopes["below"], dDbeta_dw_above=slopes["above"],
                   O_follow=float(O_f), O_diabatic=float(O_d), cutoff_limited=bool(cutoff_limited))

        def fmt(x):
            return "n/a" if x is None else f"{x * 1e6:.4g}"
        notes.append(f"anticrossing (composite minimum gap) at w = {wc:.1f} nm (isolated-beam phase matching "
                     f"{wc_iso:.1f} nm): 2 kappa = {2e3 * kappa:.4g} rad/um, d Delta beta/dw = {dbdw * 1e6:.4g} "
                     f"rad/um^2 (hyperbola fit {fmt(slopes['below'])} below, {fmt(slopes['above'])} above; larger used)")
    else:
        O = o_chip[0]                                 # tip fundamental: adiabatically connected to the emitting mode
        out.update(crossing=False, w_cross_nm=None, w_cross_isolated_nm=None, kappa_per_nm=None, dDbeta_dw=None,
                   dDbeta_dw_below=None, dDbeta_dw_above=None, O_follow=float(O), O_diabatic=float(O),
                   cutoff_limited=False)
        why = ("the beam mode is still above the chip mode at the tip (tip too wide)" if g_tip >= 0
               else "the beam mode is below the chip mode even at full width")
        notes.append(f"no phase-matching crossing between the tip and the beam width ({why}): the light follows the "
                     "fundamental x-even supermode (adiabatically connected to the full-width mode the dot emits into) "
                     "and eta_t is its overlap with the chip mode at the tip")
    out.update(tip_resolved=tip_resolved, res_nm=float(res))
    out["notes"] = notes
    return out


KAPPA_L_MIN = 3.0   # [A] Landau-Zener validity threshold on kappa L (physics check finding 9: "well above 1")
TIP_CELLS = 5.0     # [A] a taper tip must span at least 5 grid steps (review finding 3)


def taper_computed(chip, beam, lambda_nm, w_tip_nm, L_taper_um, pol="TE", res_nm=None):
    """eta_t for a linear width taper of length L (Landau-Zener + tip overlaps, brief 2.5) [DR/A].

    L = 0 is the sudden limit: eta_t = O_sudden, the full-width mode projected on the chip mode (physics check finding 9).
    For a crossing with kappa L < KAPPA_L_MIN the Landau-Zener form is outside its validity: lz_valid = False and a note
    says so (the number is still returned). lz_valid is also False for a cut-off-limited crossing and for an
    under-resolved tip (taper_scan cutoff_limited / tip_resolved)."""
    sc = dict(taper_scan(chip, beam, float(lambda_nm), float(w_tip_nm), pol, res_nm))
    notes = list(sc.pop("notes"))
    L_nm = float(L_taper_um) * 1e3
    kL = None
    if L_nm <= 0:
        P, dbdz, lz_valid = 0.0, math.inf, False
        eta = sc["O_sudden"]
        notes.append(f"zero-length taper: sudden limit, eta_t = overlap of the full-width mode with the chip mode "
                     f"({eta:.4f})")
    elif not sc["crossing"]:
        P, dbdz, lz_valid = 1.0, None, bool(sc["tip_resolved"])
        eta = eta_t_from_overlaps(P, sc["O_follow"], sc["O_diabatic"])
    else:
        dbdz = sc["dDbeta_dw"] * (beam.w_nm - w_tip_nm) / L_nm
        P = landau_zener(sc["kappa_per_nm"], dbdz)
        kL = sc["kappa_per_nm"] * L_nm
        lz_valid = kL >= KAPPA_L_MIN and not sc["cutoff_limited"] and bool(sc["tip_resolved"])
        eta = eta_t_from_overlaps(P, sc["O_follow"], sc["O_diabatic"])
        if sc["cutoff_limited"]:
            notes.append("the anticrossing is cut-off-limited (one-sided supermode pair or minimum at the search-bracket "
                         "edge): the minimum gap is not a coupling gap, so the Landau-Zener form is not valid (lz_valid "
                         "False); eta_t is indicative only")
        if kL < KAPPA_L_MIN:
            notes.append(f"kappa L = {kL:.2f} < {KAPPA_L_MIN:g}: the taper is too short for the Landau-Zener form "
                         "(kappa L well above 1 needed); eta_t is indicative only")
    U = lz_unitary(P)
    return {"eta_t": float(eta), "P_adiabatic": P, "dDbeta_dz_per_nm2": dbdz, "kappa_L": kL, "lz_valid": lz_valid,
            "unitarity_error": unitarity_error(U), "notes": notes, **sc}


# --------------------------------------------------------------------------
# Propagation, electro-optics
# --------------------------------------------------------------------------
def eta_prop(alpha_dB_cm, L_cm):
    """10^(-alpha L / 10) [DR]."""
    if alpha_dB_cm < 0 or L_cm < 0:
        raise ValueError("loss and length must be >= 0")
    return float(10.0 ** (-alpha_dB_cm * L_cm / 10.0))


def vpi_L_Vcm(lambda_nm, gap_um, n_eo, r33_pm_V, gamma_eo):
    """Single-arm V_pi L = lambda g / (n^3 r33 Gamma_EO) in V cm (brief 4) [DR]; half of it for push-pull.
    None when Gamma_EO = 0 (no LN in the mode). With xi_rf = 1 (RF field uniform at V/g over the LN) this is a LOWER
    BOUND, "V_pi L >= ...": with Churaev 2023's own Gamma (38 %, 6 um gap) it gives 8.08 V cm against their measured 8.8
    (physics check finding 5)."""
    if gamma_eo <= 0:
        return None
    v_m = (lambda_nm * 1e-9) * (gap_um * 1e-6) / (n_eo ** 3 * r33_pm_V * 1e-12 * gamma_eo)
    return float(v_m * 100.0)


# --------------------------------------------------------------------------
# Whole chain
# --------------------------------------------------------------------------
def chain(chip: ChipGeom, beam: BeamGeom, *, lambda_nm, n_host, F_bg, pos_factor=1.0, dipole_projection=1.0,
          pol="TE", f_dir_mode="symmetric", mirror_R=0.0, mirror_phase_ok=True, chiral_D=0.0,
          eta_t_mode="entered", eta_t_entered=0.95, w_tip_nm=100.0, L_taper_um=20.0,
          alpha_dB_cm=1.1, L_chip_mm=5.0, eta_coupler_out=1.0,
          eo_gap_um=6.0, xi_rf=1.0, r33_pm_V=R33_PM_V, gamma0_ns=None, k_nr_ns=0.0, res_nm=None):
    """Every stage of the chain (brief 2, 4, 5). Raises ValueError for a geometry with no guided mode.

    Keyword defaults are the hybrid_waveguide registry defaults (structures.HYBRID_WAVEGUIDE), with the same provenance:
    eta_t_entered 0.95 [E] (class value; Davanco et al., Nat. Commun. 8, 889 (2017) FDTD > 98 % for its 20 um GaAs/Si3N4
    transformer [V]); w_tip_nm 100 and L_taper_um 20 [E] (Davanco 2017: GaAs tapered to 100 nm over a 20 um mode
    transformer [V]); alpha_dB_cm 1.1 [E] (Davanco 2017 Si3N4 ~1.1 dB/cm [V]); L_chip_mm 5 [A]; eta_coupler_out 1 [A]
    (on-chip number); eo_gap_um 6 (Churaev et al., Nat. Commun. 14, 3499 (2023) electrode gap [V]); xi_rf 1 [A] (uniform
    RF field: V_pi L lower bound); pos_factor 1 [A] (dot at the beam centre); f_dir_mode symmetric [DR]."""
    lam = float(lambda_nm)
    notes = list(fit_margins(chip, beam, lam, pol, res_nm or default_res(lam))[1])
    dip = (1.0, 0.0, 0.0) if pol == "TE" else (0.0, 1.0, 0.0)
    s3 = iiiv_section_mode(chip, beam, lam, pol, res_nm, dip, n_host=n_host)
    sc = chip_section_mode(chip, beam, lam, pol, res_nm)
    Fw0 = F_wg(s3["A_eff_um2"], lam, n_host, s3["n_g"], pos_factor) * dipole_projection
    fd, rate_fac = f_dir(f_dir_mode, mirror_R, mirror_phase_ok, chiral_D)
    Fw = Fw0 * rate_fac
    b = beta(Fw, F_bg)
    if eta_t_mode == "computed":
        tc = taper_computed(chip, beam, lam, w_tip_nm, L_taper_um, pol, res_nm)
        eta_t = tc["eta_t"]
        notes += tc["notes"]
    elif eta_t_mode == "entered":
        tc = None
        eta_t = float(eta_t_entered)
    else:
        raise ValueError("eta_t_mode must be entered | computed")
    ep = eta_prop(alpha_dB_cm, L_chip_mm / 10.0)
    eta_chip = fd * eta_t * ep
    eta_out = eta_chip * eta_coupler_out
    # on-chip vs off-chip unitaries (Loudon): the composed loss is a product, energy conserved stage by stage
    stages = [loss_beamsplitter(x) for x in (eta_t, ep, eta_coupler_out)]
    u_err = max(unitarity_error(U) for U in stages)
    gamma_ln = sc["Gamma_LN_EO"]
    gamma_eo = xi_rf * gamma_ln
    n_eo = sc["n_LN_seen"] if gamma_ln > 0 else float("nan")
    r33_applies = (chip.cut == "x" and pol == "TE") or (chip.cut == "z" and pol == "TM")
    vpl = vpi_L_Vcm(lam, eo_gap_um, n_eo, r33_pm_V, gamma_eo) if (gamma_ln > 0 and r33_applies) else None
    vpl_bound = "lower bound" if xi_rf >= 1.0 else "estimate"
    if vpl is not None:
        notes.append(f"V_pi L >= {vpl:.3g} V cm ({vpl_bound}: xi_rf = {xi_rf:g}, uniform RF field over the LN; with "
                     "Churaev et al., Nat. Commun. 14, 3499 (2023)'s own Gamma the formula is 8-10 % below their measured "
                     "V_pi L)")
    if gamma_ln > 0 and not r33_applies:
        notes.append(f"{chip.cut}-cut {pol}: the in-plane drive reaches r13, not r33; V_pi L is not modelled for this "
                     "orientation")
    if s3["mode_count"] > 1:
        notes.append(f"the composite III-V-on-chip section guides {s3['mode_count']} {pol} modes at {lam:g} nm; F_wg uses the fundamental only")
    if sc["mode_count"] > 1:
        notes.append(f"chip section is multimode at {lam:g} nm ({sc['mode_count']} guided {pol} modes)")
    if sc["hybridisation_warning"]:
        notes.append(sc["hybridisation_warning"])
    b_lo, b_hi = beta(Fw, F_BG_RANGE[0]), beta(Fw, F_BG_RANGE[1])
    notes.append(f"beta = {b:.3f} at the entered F_bg = {float(F_bg):g}; over the class range F_bg {F_BG_RANGE[0]:g}-"
                 f"{F_BG_RANGE[1]:g} [E] beta spans {b_hi:.3f}-{b_lo:.3f} (F_bg is not computed: needs a 3D dipole "
                 "calculation)")
    out = {
        "F_wg": Fw, "F_wg_bare": Fw0, "F_bg": float(F_bg), "beta": b, "f_dir": fd, "beta_R": fd * b,
        "beta_F_bg_range": {"F_bg_lo": F_BG_RANGE[0], "beta_at_lo": b_lo, "F_bg_hi": F_BG_RANGE[1], "beta_at_hi": b_hi},
        "eta_t": eta_t, "eta_t_mode": eta_t_mode, "eta_prop": ep, "eta_coupler_out": float(eta_coupler_out),
        "eta_chip": eta_chip, "eta_chip_out": eta_out,
        "n_eff_iiiv": s3["n_eff"], "n_g_iiiv": s3["n_g"], "n_g_iiiv_material_dispersive": s3["n_g_material_dispersive"],
        "A_eff_um2": s3["A_eff_um2"], "eps_dot": s3["eps_dot"], "eps_dot_grid": s3["eps_dot_grid"],
        "beam_fraction": s3["beam_fraction"], "ez_energy_fraction": s3["ez_fraction"], "mode_count_iiiv": s3["mode_count"],
        "n_eff": sc["n_eff"], "n_g": sc["n_g"], "n_g_material_dispersive": sc["n_g"], "n_g_frozen": sc["n_g_frozen"],
        "Gamma_LN_E2": sc["Gamma_LN_E2"], "Gamma_LN_EO": gamma_ln, "Gamma_EO": gamma_eo, "mode_count": sc["mode_count"],
        "n_eff_other_pol": sc["n_eff_other_pol"], "sin_energy_fraction": sc["sin_energy_fraction"],
        "V_pi_L_Vcm": vpl, "V_pi_L_bound": vpl_bound if vpl is not None else None,
        "V_pi_L_note": (f"V_pi L >= value ({vpl_bound}): single arm, room temperature; half for push-pull; uses "
                        f"Gamma_LN_EO (electro-optic overlap), not the field fraction Gamma_LN_E2; electrode gap "
                        f"{eo_gap_um:g} um (default: Churaev 2023 6 um [V]), xi_rf {xi_rf:g} [A] (uniform RF field), "
                        f"r33 {r33_pm_V:g} pm/V " + R33_SOURCE),
        "unitarity_error": u_err, "taper": tc, "notes": notes,
    }
    # coupling OFF counterfactual (brief 5): g_d -> 0 (guided channel removed), everything else unchanged. The OFF lifetime
    # is the lifetime with only the background channel F_bg; it is not a measurable "no-structure" lifetime unless F_bg = 1
    # (physics check finding 8). What an experiment measures against bulk is tau_bulk / tau_on = Gamma_on / Gamma_bulk.
    off = {"label": "guided channel removed (only the background channel F_bg)", "F_wg": 0.0, "beta": 0.0, "beta_R": 0.0,
           "eta_chip_out": 0.0}
    if gamma0_ns:
        g_on = gamma0_ns * (F_bg + Fw) + k_nr_ns
        g_off = gamma0_ns * F_bg + k_nr_ns
        off["tau_ratio_off_on"] = float(g_on / g_off) if g_off > 0 else None
        off["tau_bulk_over_tau_on"] = float(g_on / (gamma0_ns + k_nr_ns))
    out["off"] = off
    return out
