"""Do the levels of the two dots line up at the step? [DR]

Both electrical sources (drives oneway and onehole) let the carrier hop from the injector dot A to the dot B and call the
step "resonance", level 0. This module calculates the energy the carrier really wins by that hop (the gain) with the
carriers that sit in the two dots at that moment; resonance means 0. A counter field (positive = it pulls the carrier
back to A) and a sheet of ionised dopants in the thin barrier between A and the layer that fills it move the gain by
-0.1 x field (kV/cm) x centre distance (nm). The energies are those of the pair the drive already has.

Left out: the image of the moving carrier itself, the strain of the neighbour dot and correlation. The stack solvers
behind the default fields contain no dot charges.

Units: meV, nm, kV/cm, cm^-2.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import onehole_source as oh
from . import oneway_source as osm

ERROR_MEV = 75.0                     # [E] band offsets and bowing of the injector 50, strain 45, dot size 20, Coulomb 10
_SHEET = 1809.51                     # [DR] e / eps0 as kV/cm per 1e12 charges per cm^2
EPS_R = 12.5                         # [E] permittivity of the barrier


@dataclass(frozen=True)
class Alignment:
    gain0_meV: float                 # gain of the hop without any field
    field_kVcm: float                # entered counter field
    sheet_kVcm: float                # field of the entered dopant sheet
    distance_nm: float               # centre of A to centre of B
    mismatch_meV: float              # gain of the hop with both fields; 0 = the levels line up
    needed_field_kVcm: float         # total field (dopant sheet included) that lines them up
    needed_sheet_cm2: float          # dopants to add to the entered sheet; negative = of the other sign
    terms: dict                      # the named parts of gain0, meV


def sheet_field_kVcm(N, eps_r=EPS_R):
    """Field of a sheet of N ionised dopants per cm^2 [DR]."""
    return _SHEET / eps_r * N / 1e12


def _align(terms, distance_nm, field_kVcm, sheet_cm2, eps_r):
    gain0 = sum(terms.values())
    sheet = sheet_field_kVcm(sheet_cm2, eps_r)
    mismatch = gain0 - 0.1 * (field_kVcm + sheet) * distance_nm
    return Alignment(gain0_meV=gain0, field_kVcm=field_kVcm, sheet_kVcm=sheet, distance_nm=distance_nm,
                     mismatch_meV=mismatch, needed_field_kVcm=10.0 * gain0 / distance_nm,
                     needed_sheet_cm2=mismatch / (0.1 * distance_nm * sheet_field_kVcm(1.0, eps_r)), terms=terms)


def electron_hop(pair, distance_nm, field_kVcm=0.0, sheet_cm2=0.0, *, electrons=2, injector_depth_meV=0.0,
                 injector_pair=None, eps_r=EPS_R) -> Alignment:
    """Hop of one of `electrons` (2 or 1) from A into B with six holes (s2 p4) [DR]. pair = the oneway_source.DotPair of
    the run (screened); injector_pair = the pair of an injector of another width, for its charging energy.
    injector_depth_meV = how much deeper A binds its electron than B."""
    U_A = (injector_pair or pair).U_inj_meV
    terms = {"charging_A": U_A - pair.V_ee_meV if electrons == 2 else 0.0,
             "holes_s": 2.0 * pair.U_eh_meV,
             "holes_p": 4.0 * getattr(pair, "k_p", osm.DotPair.k_p) * pair.U_eh_meV,
             "holes_on_A": -6.0 * pair.V_eh_meV,
             "injector_depth": -injector_depth_meV}
    return _align(terms, distance_nm, field_kVcm, sheet_cm2, eps_r)


def hole_hop(g, B_h_meV, field_kVcm=0.0, sheet_cm2=0.0, *, eps_r=EPS_R) -> Alignment:
    """Hop of one of g.holes (2 or 1) from A into B with its stored electrons (6 or 2) [DR]. g = onehole_drive.Geometry,
    B_h_meV = hole depth of B of the level solver."""
    V = g.attraction
    if g.dot.stored == 6:
        W = 2.0 * g.dot.U_eh_meV + 4.0 * oh._attraction_B(g.dot)[1]
        cross = 2.0 * V[0] + 4.0 * V[1]
    else:
        W, cross = 2.0 * g.dot.U_eh_meV, 2.0 * V[0]
    terms = {"depth": B_h_meV - g.injector_B_h,
             "charging_A": (g.holes - 1) * g.L1,
             "electrons_on_B": W,
             "electrons_on_A": -cross}
    return _align(terms, g.distance_nm, field_kVcm, sheet_cm2, eps_r)
