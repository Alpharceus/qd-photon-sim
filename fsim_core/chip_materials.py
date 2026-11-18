"""Dispersion of the on-chip waveguide materials (SiN, SiO2, LiNbO3) and the III-V hosts at the dot wavelength.

Sellmeier form n^2 = 1 + sum_i B_i lambda^2 / (lambda^2 - C_i), lambda in um (physics brief .workers/wg/physics-brief.md
section 3.3). The coefficient rows were confirmed by the orchestrator on 2026-11-18 against the refractiveindex.info
transcriptions of Luke 2015, Malitson 1965 and Zelmon 1997 ("[V via refractiveindex.info transcription of <paper>]": the
database, not the papers, was read); they give the widely quoted check values LN n_o = 2.211,
n_e = 2.138 and SiO2 1.444 at 1550 nm (verify/verify_hybrid_waveguide.py asserts those values). The LN rows are congruent
LN at 294 K (valid 0.4-5 um): use at cryogenic temperature is an extrapolation [E].

GaAs and InP are NOT re-fitted here: they reuse the repo's tabulated values (materials.MATERIAL_EXTRA, attributed to
Skauli et al., JAP 94, 6447 (2003) for GaAs, whose 930 nm entry is outside / at the edge of that fit's range and is [E]
(see TABULATED); Pettit & Turner, JAP 36, 2081 (1965) [E] for InP) through waveguide._n_extrap, i.e.
piecewise-linear between the tabulated wavelengths and an [E] linear extrapolation of the end segment up to 80 nm outside
the table. Their dn/dlambda is therefore piecewise constant (the slope of the table segment) [E].

LiNbO3 is negative uniaxial (n_e < n_o). Cross-section axes used by fsim_core.modesolver: x = in-plane transverse,
y = vertical (wafer normal), z = propagation. x-cut with propagation along crystal y puts the c axis along x (TE sees n_e,
TM sees n_o); z-cut puts c along y (TE sees n_o, TM sees n_e) [DR] (brief 3.1 table). Arbitrary propagation angles on
x-cut need off-diagonal permittivity and are not modelled.

All Sellmeier fits are room-temperature values; at cryogenic temperature they are [E] (brief pitfall 9). The GaAs / InP
table values are 300 K values too, and the LN rows are 294 K: below ~77 K every chip-side index used by the mode solver is
a room-temperature number used at cryogenic temperature [E] (physics check .workers/wg/physics-check-hybrid.md finding 7:
the III-V dn/dT falls at low temperature, so a linear 300 K -> 4 K extrapolation is not valid either). The hybrid_waveguide
structure flags this in its notes when T_K < 77.

Index offsets (physics check finding 7, brief pitfall 9): a material token may carry an additive index offset,
'<material>@<dn>' (e.g. 'Si3N4@+0.03'), so n -> n(lambda) + dn with the dispersion slope unchanged [A]. Used for the
user's SiN deposition offset (PECVD / Si-rich vs the LPCVD Luke 2015 fit).
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------
# Sellmeier rows (brief 3.3): ((B_i, C_i [um^2]), ...), valid range [um], source, tag
# --------------------------------------------------------------------------
SELLMEIER = {
    "Si3N4": {
        "terms": ((3.0249, 0.1353406 ** 2), (40314.0, 1239.842 ** 2)),
        "range_um": (0.31, 5.504),
        "tag": "V",
        "source": "[V via refractiveindex.info transcription of Luke, Okawachi, Lamont, Gaeta & Lipson, Opt. Lett. 40, 4823 "
                  "(2015)]: LPCVD stoichiometric Si3N4 (database rows checked 2026-11-18, the paper itself not re-read); "
                  "PECVD / Si-rich films differ by several percent",
    },
    "SiO2": {
        "terms": ((0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2), (0.8974794, 9.896161 ** 2)),
        "range_um": (0.21, 6.7),
        "tag": "V",
        "source": "[V via refractiveindex.info transcription of Malitson, J. Opt. Soc. Am. 55, 1205 (1965)]: fused silica "
                  "(database rows checked 2026-11-18, the paper itself not re-read)",
    },
    "LN_o": {
        "terms": ((2.6734, 0.01764), (1.2290, 0.05914), (12.614, 474.6)),
        "range_um": (0.4, 5.0),
        "tag": "V",
        "source": "[V via refractiveindex.info transcription of Zelmon, Small & Jundt, JOSA B 14, 3319 (1997)]: congruent "
                  "LiNbO3 n_o at 294 K (database rows checked 2026-11-18, the paper itself not re-read); cryogenic use is "
                  "an extrapolation [E]",
    },
    "LN_e": {
        "terms": ((2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08)),
        "range_um": (0.4, 5.0),
        "tag": "V",
        "source": "[V via refractiveindex.info transcription of Zelmon, Small & Jundt, JOSA B 14, 3319 (1997)]: congruent "
                  "LiNbO3 n_e at 294 K (database rows checked 2026-11-18, the paper itself not re-read); cryogenic use is "
                  "an extrapolation [E]",
    },
}

# III-V hosts: tabulated repo values (materials.MATERIAL_EXTRA) with an [E] 80 nm end-segment extrapolation
TABULATED = {
    "GaAs": "materials.MATERIAL_EXTRA['GaAs'] (table attributed to Skauli et al., JAP 94, 6447 (2003) at 930-1550 nm), "
            "piecewise-linear; the 930 nm entry (3.59) is [E]: it sits outside / at the edge of that fit's range (lower "
            "limit recalled as ~0.97 um, paper not re-read; physics check .workers/wg/physics-check-hybrid.md: a recalled "
            "Skauli form gives 3.557 there), so it is not a Skauli fit value; 1310 / 1550 nm entries agree with the recalled "
            "form [E]; end-segment extrapolation <= 80 nm [E]",
    "InP": "materials.MATERIAL_EXTRA['InP'] (Pettit & Turner, JAP 36, 2081 (1965)) [E], piecewise-linear; end-segment "
           "extrapolation <= 80 nm [E]",
}
EXTRAP_TOL_NM = 80.0             # [E] same tolerance as waveguide._n_extrap's default

MATERIALS = ("air", "SiO2", "Si3N4", "LN", "GaAs", "InP")
LN_CUTS = ("x", "z")


def _sellmeier(row, lambda_nm):
    lam = float(lambda_nm) * 1e-3
    lo, hi = row["range_um"]
    if not lo <= lam <= hi:
        raise ValueError(f"Sellmeier fit valid for {lo}-{hi} um; asked {lam:g} um")
    n2 = 1.0 + sum(B * lam * lam / (lam * lam - C) for B, C in row["terms"])
    return math.sqrt(n2)


def n(material, lambda_nm, axis=None):
    """Refractive index of `material` at `lambda_nm`.

    material: 'air' | 'SiO2' | 'Si3N4' | 'LN' (axis 'o' or 'e' required) | 'GaAs' | 'InP'. Raises ValueError outside a
    fit's range or a table's [E] extrapolation window (never silently guesses)."""
    lam = float(lambda_nm)
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError(f"lambda_nm must be > 0, got {lambda_nm!r}")
    if material == "air":
        return 1.0
    if material in ("SiO2", "Si3N4"):
        return _sellmeier(SELLMEIER[material], lam)
    if material == "LN":
        if axis not in ("o", "e"):
            raise ValueError("LN needs axis='o' or axis='e'")
        return _sellmeier(SELLMEIER["LN_" + axis], lam)
    if material in TABULATED:
        from .waveguide import _n_extrap
        return float(_n_extrap(material, lam, tol_nm=EXTRAP_TOL_NM))
    raise ValueError(f"unknown chip material {material!r}; known: {list(MATERIALS)}")


def dn_dlambda(material, lambda_nm, axis=None, h_nm=1.0):
    """dn/dlambda in 1/nm by a central finite difference of half-width h_nm (one-sided at a range edge) [DR]."""
    lam = float(lambda_nm)
    try:
        return (n(material, lam + h_nm, axis) - n(material, lam - h_nm, axis)) / (2.0 * h_nm)
    except ValueError:
        pass
    try:
        return (n(material, lam + h_nm, axis) - n(material, lam, axis)) / h_nm
    except ValueError:
        return (n(material, lam, axis) - n(material, lam - h_nm, axis)) / h_nm


def source(material, axis=None):
    """Provenance string of the dispersion used for `material`."""
    if material == "air":
        return "n = 1 [DR]"
    if material == "LN":
        return SELLMEIER["LN_" + (axis or "e")]["source"]
    if material in SELLMEIER:
        return SELLMEIER[material]["source"]
    return TABULATED[material]


def ln_axis(cut, pol):
    """'e' or 'o': the LN index seen by the dominant field of a quasi-TE / quasi-TM mode (brief 3.1) [DR].

    x-cut, propagation along crystal y: c axis in plane along x -> TE sees n_e, TM sees n_o.
    z-cut: c axis vertical -> TE sees n_o, TM sees n_e."""
    cut, pol = str(cut).lower(), str(pol).upper()
    if cut not in LN_CUTS or pol not in ("TE", "TM"):
        raise ValueError(f"cut must be x|z and pol TE|TM, got {cut!r}, {pol!r}")
    if cut == "x":
        return "e" if pol == "TE" else "o"
    return "o" if pol == "TE" else "e"


def ln_eps_diag(cut, lambda_nm):
    """(eps_xx, eps_yy, eps_zz) of LiNbO3 in the cross-section frame (x lateral, y vertical, z propagation) [DR].

    x-cut, propagation along crystal y: (n_e^2, n_o^2, n_o^2). z-cut: (n_o^2, n_e^2, n_o^2)."""
    no2, ne2 = n("LN", lambda_nm, "o") ** 2, n("LN", lambda_nm, "e") ** 2
    cut = str(cut).lower()
    if cut == "x":
        return (ne2, no2, no2)
    if cut == "z":
        return (no2, ne2, no2)
    raise ValueError(f"LN cut must be 'x' or 'z', got {cut!r}")


def eps_tensor(material, lambda_nm):
    """Diagonal relative permittivity (eps_xx, eps_yy, eps_zz) of a cross-section material token.

    Tokens: a number (non-dispersive isotropic index), 'air', 'SiO2', 'Si3N4', 'GaAs', 'InP', 'LN:x', 'LN:z', and any
    isotropic token with an additive index offset '<token>@<dn>' (e.g. 'Si3N4@+0.03') [A]."""
    if isinstance(material, (int, float)):
        e = float(material) ** 2
        return (e, e, e)
    tok = str(material)
    if tok.startswith("LN:"):
        return ln_eps_diag(tok[3:], lambda_nm)
    base, _, off = tok.partition("@")
    e = (n(base, lambda_nm) + (float(off) if off else 0.0)) ** 2
    return (e, e, e)


def offset_token(material, dn):
    """'<material>@<dn>' when dn != 0 else the plain token (see eps_tensor) [A]."""
    dn = float(dn)
    return f"{material}@{dn:+.6g}" if dn != 0.0 else str(material)
