"""Electrical one-hole-per-cycle drive ("electrical_one_hole") of the composable engine: parameters, `pair_of`,
`resolve` and the `onehole` solver. The physics is fsim_core/onehole_source.py (stored electrons, hole hop, photon,
closed cavity, loading of the injector, overlap); this module only wires a level-solved InAs dot, the cavity and the
engine's rates into it.

A dot B keeps two or six electrons through an always-on contact. A small flat InAs dot A (the injector, in the same
barrier material) is filled from a p-type well, left with exactly one or two holes, and passes one of them to B through a
thin barrier whose thickness follows from the entered hop time. The photon is stored in the closed cavity and released
by the clock; a removal step then clears a hole left in B. A third terminal empties the well during the step.

Flow: the drive planner (drives.py) puts the raw parameters in plan.inputs["onehole"]; engine._prepare calls `resolve`,
which builds the geometry (`pair_of`), checks the cavity (plan.inputs["onehole_resolved"]); `OneHoleSolver` runs the
cycle.

[A] The closed cavity quality factor, the electrically opened output, the contact, relaxation and hop times and the
barrier geometry are assumptions; no such device has been made. Energies meV, times ps, lengths nm unless a name says
otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from scipy.optimize import brentq

from .. import disk_levels
from .. import dot_levels
from .. import gate_clock as gc
from .. import injector_reservoir as ir
from .. import mirror_output as mo
from .. import onehole_source as oh
from .. import oneway_source as osm
from .. import pair_alignment as pa
from .. import swept_cavity as sc
from .. import turnstile as ts
from ..lindblad import HBAR_MEV_NS
from .. import materials as material_mod
from . import materials, turnstile_drive
from .params import ParamSpec
from .registry import Solver
from .types import DrivePlan, SolverResult

MECHANISM = "one-hole"
SUMMARY = ("One hole per clock cycle tunnels from a small injector dot into an InAs dot that keeps two or six "
           "electrons. The photon goes into a closed cavity, a new s electron blocks reabsorption, and a slow "
           "electrical opening releases it. Model calculation; no such device has been made.")

_SOURCE = "one-hole source model default [A]"
_HBAR_UEV_NS = HBAR_MEV_NS * 1000.0            # ueV ns: rates of the engine -> energies of the core
_LENS = {"U_ee": 0.29, "U_eh": 0.43, "U_hh": 0.70}   # [E] lens-shaped over flat-disk Coulomb energies, minus 1
_MONOLAYER_NM = 0.2935                         # nm, one atomic layer
_DEEPER_MEV = 200.0                            # meV, deeper wells of the second barrier figure
_B_RANGE_NM = (0.5, 15.0)                      # [A] barrier thicknesses searched
_B_START_NM = 3.3                              # [A] first guess of the barrier
_B_START_CALC_NM = 8.0                         # [A] first guess of the barrier with calculated levels
_P_OVER_S = 1.4                                # [DR] coupling of the excited levels of the two dots over the ground one
_FILL_PS = 200.0                               # [A] fill of the injector in the cycle length
_WINDOW = 8.0                                  # [A] photons are counted 8 hbar / (open width) past the opening
_WELL_EDGE_MEV = -60.0                         # [A] first level of the injector relative to the well's band edge
_WELL_MASS_RATIO = 1.8                         # [E] well mass / dot mass of a hole
_FILL_LEVEL_MEV = 3.0                          # [A] level above the band edge during the fill
_SURPLUS = 0.01                                # surplus of the loading (onehole_source.loading)
_MAX_STEP_PS = 300                             # ps, longest step the automatic choice looks at (onehole_source.run)
_OPEN_MIN_MEV = -72.0                          # [A] lowest level the calculation was tried at
_WIDE_LINE_UEV = 400.0                         # [DR] above it the overlap of the release is only an upper value
_MAX_DETUNING_UEV = 2000.0                     # [A] checked against a second program up to here
_MAX_FEWER = 0.05                              # [A] two stored: share of dots without an s electron, which take light back
_LATE_ROUNDING = 1e-4                          # [A: numerical] a late-light share above -this counts as zero
_PAIR_NOTE_MEV = 5.0                           # [A] a calculated gap of the levels above this is named in a note
_PARAM_NAMES = ("stored", "holes", "injector_diameter_nm", "injector_height_nm", "hop_ps", "contact_ps", "relax_ps",
                "extra_width_meV", "lens_share", "hole_gap_factor", "fermi_offset_meV", "step_ps", "hold_ps",
                "removal_ps", "depletion_meV", "auger_ps", "Q_closed", "leak_ueV", "open_rise_ps", "f_rep_MHz",
                "gate", "fill_ps", "wait_ps", "gate_rc_ps", "fill_gain_meV", "wait_gain_meV", "fill_contact_ps",
                "escape_per_ns", "off_line_life_ns", "layer_sink", "seventh_meV", "wait_depth_meV", "jitter_ps",
                "open_gain_meV", "open_ps", "close_ps", "removal_gain_meV", "donors_cm2", "dipole_nm",
                "electron_leak_per_ns", "gate_donors_cm2", "electron_lever",
                "pair_levels", "counter_field_kVcm", "barrier_sheet_cm2", "injector_sb", "injector_ga", "fill_depth_meV",
                "fill_share", "s_fill_share")
_ARM = "mirror arm"
_ARM_NAMES = ("arm_coupling_ueV", "arm_round_trip_ps", "arm_loss", "arm_swing", "chip_mirror", "chip_phase",
              "arm_feed_ps")
_ARM_SOURCE = "design calculation of the output through an arm that ends in a mirror [DR]"
_ARM_SHOWN = {"output": [_ARM], "gate": ["real"]}
_GATE_DEFAULTS = {          # used only with gate = "real"
    "gate": ("ideal", "A", "the gate assumed by the one-hole source model [A]"),
    "fill_ps": (1300.0, "A", "clock found with the cycle calculation at 77 K [A]"),
    "wait_ps": (250.0, "A", "clock found with the cycle calculation at 77 K [A]"),
    "gate_rc_ps": (7.5, "E", "gate time constant of a small patch, 6 to 9 ps [E]"),
    "fill_gain_meV": (34.0, "DR", "gate stack solved at a fill voltage of +0.34 V [DR]"),
    "wait_gain_meV": (-8.0, "DR", "gate stack solved at the wait voltage [DR]"),
    "fill_contact_ps": (19.7, "DR", "tunnelling through 2.5 nm of InAlAs [DR]"),
    "escape_per_ns": (0.01, "E", "escape of a hole over the fill barrier near 100 K, class value [E]"),
    "off_line_life_ns": (0.0, "A", "0 takes the dot's radiative lifetime [A]"),
    "layer_sink": (1.0, "DR", "charge layers of the stack as calculated [DR]"),
    "seventh_meV": (55.0, "E", "p-d gap of a lens-shaped dot; the level solver's hard-wall disk gives 76 [E]"),
    # [A] the fixed rest voltage of the gate stack, which sets how rarely that hole leaves the injector through the contact
    "wait_depth_meV": (44.0, "A", "rest voltage of the gate stack [A]"),
    "jitter_ps": (0.0, "A", "0 takes the clock as perfect [A]"),
}


# ------------------------------------------------------------------ parameters
def _P(name, unit, default, tex, help, *, lo=None, hi=None, scale="lin", choices=None, tag="A", source=_SOURCE,
       visible_if=None):
    return ParamSpec(name, unit, default, lo=lo, hi=hi, scale=scale, tag=tag, source=source, help=help, tex=tex,
                     choices=choices, sweepable=choices is None, visible_if=visible_if)


def params() -> list:
    """ParamSpecs of the one-hole source (the detector inputs irf_ps and bg_frac are added by drives.py)."""
    return [
        _P("stored", "", "6", r"N_{\mathrm e}",
           "Electrons the dot keeps: a full s and p shell (6) or a full s shell (2).", choices=("6", "2")),
        _P("holes", "", "two", r"N_{\mathrm h}",
           "Holes prepared in the injector. One of them hops; with two, the second is held back by the charging "
           "energy.", choices=("two", "one")),
        _P("injector_diameter_nm", "nm", 20.0, r"D_{\mathrm A}",
           "Base of the injector dot. 15 to 20 nm loads reliably and locks the second hole; an injector as wide as a "
           "38 nm dot does neither.", lo=10.0, hi=40.0),
        _P("injector_height_nm", "nm", 2.5, r"h_{\mathrm A}", "Height of the injector dot. It must be clearly flatter than the optical dot, or electrons enter it.", lo=1.0,
           hi=6.0),
        _P("injector_sb", "1", 0.0, r"x_{\mathrm{Sb}}",
           "Antimony share of the injector dot, InAs(1-x)Sb(x). Used only with calculated levels.", lo=0.0, hi=0.4),
        _P("injector_ga", "1", 0.0, r"y_{\mathrm{Ga}}",
           "Gallium share of the injector dot, In(1-y)Ga(y)As(1-x)Sb(x). Used only with calculated levels. The levels of "
           "this alloy are uncertain by about 80 meV.", lo=0.0,
           hi=0.6),
        _P("hop_ps", "ps", 5.0, r"\tau_{\mathrm{hop}}",
           "Time of the hole's hop from the injector in resonance. The barrier thickness that gives it is computed.",
           lo=0.5, hi=200.0, scale="log"),
        _P("contact_ps", "ps", 5.0, r"\tau_{\mathrm c}",
           "Time in which the always-on contact moves one electron into a free place.", lo=0.5, hi=200.0, scale="log"),
        _P("relax_ps", "ps", 4.0, r"\tau_{\mathrm{ps}}",
           "Time in which a p electron drops into an empty s place. 4 ps from one measured line width of a GaAs-based "
           "dot (Loebl et al., arXiv:1810.00891).", lo=0.5, hi=200.0, scale="log", tag="E",
           source="Loebl et al., arXiv:1810.00891 [E]"),
        _P("extra_width_meV", "meV", 0.6, r"w_{\mathrm{inj}}",
           "Extra full width of the hop's resonance, the same assumption as in the one-way drive. A wider resonance "
           "lets the second hole through more easily.", lo=0.0, hi=5.0),
        _P("lens_share", "1", 0.6, r"s_{\mathrm{lens}}",
           "Coulomb energies between the level solver's flat disk (0) and the published values of a lens-shaped dot "
           "(1: U_ee x 1.29, U_eh x 1.43, U_hh x 1.70; Gong et al., arXiv:0708.3469).", lo=0.0, hi=1.2, tag="E",
           source="Gong et al., arXiv:0708.3469 [E]"),
        _P("hole_gap_factor", "1", 0.65, r"f_{\Delta_h}",
           "Factor on the level solver's hole shell gaps (published over solved at 25 nm: 0.66).", lo=0.3, hi=1.0,
           tag="E", source="published over solved hole shell gap at 25 nm [E]"),
        _P("fermi_offset_meV", "meV", 0.0, r"x_{\mathrm F}",
           "Fermi level of the n-type layer above the last stored electron. 0 = the value with the most photons.",
           lo=0.0, hi=200.0),
        _P("step_ps", "ps", 0.0, r"t_{\mathrm{step}}",
           "Length of the step in which the hole hops and the photon is made. 0 = the length with the most photons.",
           lo=0.0, hi=300.0),
        _P("hold_ps", "ps", 15.0, r"t_{\mathrm{hold}}",
           "Pause between the step and the opening. Negative: the output starts to open that long before the step "
           "ends.", lo=-100.0, hi=200.0),
        _P("removal_ps", "ps", 100.0, r"t_{\mathrm{rem}}",
           "Removal step: the line returns to the open cavity so that a hole left in the dot cannot make a photon in "
           "the next cycle. 0 = no removal. With the real gate and open_ps = 0 there is no removal phase: the output "
           "stays open longer by this time.", lo=0.0, hi=500.0),
        _P("depletion_meV", "meV", 200.0, r"E_{\mathrm{dep}}",
           "How far below its band edge the Fermi level of the injector's p-type well lies during the step. About "
           "45 meV is enough at 77 K and 150 meV at 150 K. A negative value is a well that stays full, as with only "
           "two terminals: the injector then refills in most cycles.", lo=-20.0, hi=400.0),
        _P("auger_ps", "ps", 0.0, r"\tau_{\mathrm{Aug}}",
           "Auger loss time of the hole with the stored electrons. 0 = no Auger loss; not measured for six electrons.",
           lo=0.0, hi=10000.0),
        _P("Q_closed", "1", 8e5, r"Q_{\mathrm{cl}}",
           r"Quality factor $Q_{\mathrm{cl}}$ of the cavity with the output closed; the TOTAL internal loss is "
           r"$E_X/Q_{\mathrm{cl}}$.", lo=1e4, hi=1e8, scale="log"),
        _P("leak_ueV", "ueV", 0.2, r"\hbar\kappa_{\mathrm{cl}}", "Output leak while the cavity is closed.", lo=0.0,
           hi=50.0),
        _P("open_rise_ps", "ps", 50.0, r"t_{\mathrm{open}}", "Opening time of the output.", lo=0.0, hi=1000.0),
        _P("f_rep_MHz", "MHz", 500.0, r"f_{\mathrm{rep}}",
           "Clock rate. The cycle (fill, loading, step, pause, opening, counting window, removal) must fit into the "
           "period; a negative pause shortens it, but never below the step.", lo=1.0,
           hi=5000.0, scale="log"),
    ] + gc.params(_GATE_DEFAULTS) + [
        _P("open_gain_meV", "meV", gc.OPEN_GAIN, r"E_{\mathrm{open}}",
           "Level while the output is open: the energy a hole would gain by hopping from the injector to the dot. A "
           "more negative level moves the lines of the dot further from the cavity. Not below -72 meV: lower levels "
           "have not been calculated. With two stored electrons a level is refused when "
           "more than 5 % of the dots would have no s electron there.", lo=_OPEN_MIN_MEV, hi=50.0, tag="E",
           source="open level of the gate cycle, gate_clock.OPEN_GAIN [E]", visible_if={"gate": ["real"]}),
        _P("open_ps", "ps", 0.0, r"t_{\mathrm{win}}",
           "Time from the start of the opening until the output starts to close. 0 = automatic: the output stays open "
           "until the end of the cycle. Otherwise at least open_rise_ps.", lo=0.0, hi=2000.0,
           visible_if={"gate": ["real"]}),
        _P("close_ps", "ps", 0.0, r"t_{\mathrm{close}}",
           "Time in which the output closes while the gate stays at the open level. Used when open_ps is above 0.",
           lo=0.0, hi=2000.0, visible_if={"gate": ["real"]}),
        _P("removal_gain_meV", "meV", 0.0, r"E_{\mathrm{rem}}",
           "Level of the removal after the output has closed, 0 = the level of the step. Used when open_ps is above 0.",
           lo=_OPEN_MIN_MEV, hi=50.0, visible_if={"gate": ["real"]}),
        _P("donors_cm2", "cm^-2", 0.0, r"N_{\mathrm D}",
           "Donors in the doped layer behind the dots. The gate takes electrons out of this layer at a low level, which "
           "slows it, and its electrons above 5e11 absorb light in the closed cavity. 0 = not checked.", lo=0.0, hi=5e12,
           tag="DR", source="solved gate stack of the design notes [DR]", visible_if={"gate": ["real"]}),
        _P("dipole_nm", "nm", gc.FIELD_SHIFT_NM, r"d_{z}",
           "Dipole length of the dot: its lines move by this times the change of the field when the gate moves. An "
           "estimate; the overlap depends on it.", lo=0.0, hi=2.0, tag="E",
           source="dipole length of the line shift, gate_clock.FIELD_SHIFT_NM [E]", visible_if={"gate": ["real"]}),
        _P("electron_leak_per_ns", "1/ns", 0.0, r"\gamma_{\mathrm e}",
           "Electrons that leave a full p shell of the dot per ns while the photon is made and released; the contact "
           "puts them back. 0 = no leak. Only with six stored electrons.", lo=0.0, hi=10.0, tag="DR",
           source="electron leak of the solved gate stack [DR]", visible_if={"gate": ["real"]}),
        _P("gate_donors_cm2", "cm^-2", 0.0, r"N_{\mathrm G}",
           "Donors in the doped gate layer. The gate takes electrons out of this layer at a high level, which slows it, "
           "and its electrons above 5e11 absorb light in the closed cavity. 0 = not checked.", lo=0.0, hi=5e12, tag="DR",
           source="solved gate stack of the design notes [DR]", visible_if={"gate": ["real"]}),
        _P("electron_lever", "1", 0.0, r"\lambda_{\mathrm e}",
           "How far the electron level of the dot moves per meV of the gate level. 0 = the distance of the supplying "
           "layer from the dot over the distance between the dots; the solved gate stack gives 1.14.", lo=0.0, hi=2.0,
           tag="DR", source="solved gate stack of the design notes [DR]", visible_if={"gate": ["real"]}),
        _P("pair_levels", "", "assumed", r"\mathrm{align}",
           "Whether the hole levels of the two dots line up at the step: taken for granted (assumed), or the gap that a "
           "simple balance of the charges and the field gives is used in the gate cycle (calculated).",
           choices=("assumed", "calculated"), visible_if={"gate": ["real"]}),
        _P("output", "", "width", r"\mathrm{out}",
           "Output of the closed cavity: a width that opens in time (width), or a guide with a mirror at the end of one "
           "arm whose phase electrons switch and a partial mirror towards the chip (mirror arm, needs the real gate). "
           "Calculated; nobody has built it.", choices=("width", _ARM), visible_if={"gate": ["real"]}),
        _P("arm_coupling_ueV", "ueV", 2.754, r"\hbar G_0",
           "Width of the cavity into the open guide, both directions together.", lo=0.1, hi=50.0, tag="DR",
           source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("arm_round_trip_ps", "ps", 5.2, r"\tau_{\mathrm{arm}}", "Run time of the light to the mirror and back.",
           lo=0.5, hi=50.0, tag="DR", source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("arm_loss", "1", 0.1437, r"A_{\mathrm{arm}}", "Share of the light lost on one round trip in the arm.", lo=0.0,
           hi=0.9, tag="DR", source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("arm_swing", "1", 0.668, r"\Delta\phi/\pi",
           "Change of the phase of the arm between closed and open, in units of pi.", lo=0.0, hi=2.0, tag="DR",
           source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("chip_mirror", "1", 0.715, r"r_{\mathrm c}",
           "Amplitude that the partial mirror on the chip side sends back. 0 = no mirror.", lo=0.0, hi=0.98, tag="DR",
           source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("chip_phase", "rad", -1.059, r"\varphi_{\mathrm c}", "Phase of the partial mirror on the chip side.",
           lo=-math.pi, hi=math.pi, tag="DR", source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("arm_feed_ps", "ps", 10.0, r"\tau_{\mathrm{feed}}",
           "Time constant of the drive that changes the phase; open_rise_ps is the ramp it passes.", lo=0.0, hi=100.0,
           tag="DR", source=_ARM_SOURCE, visible_if=_ARM_SHOWN),
        _P("counter_field_kVcm", "kV/cm", 7.1, r"F_{\mathrm{c}}",
           "Field at the dots during the step that pulls the hole back to the injector.", lo=0.0, hi=250.0, tag="DR",
           source="field of the solved gate stack at the step [DR]", visible_if={"gate": ["real"]}),
        _P("barrier_sheet_cm2", "cm^-2", 0.0, r"N_{\mathrm s}",
           "Ionised dopants in the thin barrier between the injector and the layer that fills it; their field adds to "
           "the counter field.", lo=0.0, hi=2e12, visible_if={"gate": ["real"]}),
        _P("fill_depth_meV", "meV", 0.0, r"E_{\mathrm{fill}}",
           "How deep the second hole of the injector lies below the upper edge of the hole layer in the fill. 0 = the "
           "depth that loads best.", lo=0.0, hi=200.0, tag="DR", source="solved gate stack [DR]",
           visible_if={"gate": ["real"]}),
        _P("fill_share", "1", 1.0, r"s_{\mathrm{fill}}",
           "Share of the layer's holes that stand next to the injector in the fill. A fill level that is too low pushes "
           "them to the far side of the layer. 1 = all of them.", lo=0.01, hi=1.0, tag="DR",
           source="solved gate stack [DR]", visible_if={"gate": ["real"]}),
        _P("s_fill_share", "1", 1.0, r"s_{\mathrm s}",
           "Rate at which the electron layer fills an empty s place directly, as a share of the contact rate. With six "
           "stored electrons the s level lies below the band of the layer, and 0 is right; 1 is the older assumption.",
           lo=0.0, hi=1.0),
    ]


def plan_inputs(g, vals=None) -> dict:
    """Raw one-hole parameters read through the drive's getter `g`. injector_sb and injector_ga act only with calculated
    levels, fill_depth_meV only above 0, fill_share and s_fill_share only below 1: at its default none of them is read
    (vals: the drive's values), so that it leaves no mark in the provenance."""
    idle = {"injector_sb": 0.0, "injector_ga": 0.0, "fill_depth_meV": 0.0, "fill_share": 1.0, "s_fill_share": 1.0}
    given = getattr(vals, "_d", vals or {})
    out = {n: g(n) for n in _PARAM_NAMES if n not in idle}
    out.update({n: g(n) if given.get(n) is not None and given.get(n) != v else v for n, v in idle.items()})
    if given.get("output", "width") != "width":                                 # the same: no mark at the default
        out.update({n: g(n) for n in ("output",) + _ARM_NAMES})
    return out


# ------------------------------------------------------------------ geometry
def _refuse(msg):
    """A clean refusal: SolverUnavailable is a ValueError, so callers that expect either get it."""
    from .solvers import SolverUnavailable          # solvers imports this module
    raise SolverUnavailable(f"one-hole source: {msg}")


@dataclass(frozen=True)
class Geometry:
    """Both dots, the barrier between them and the energies; no cavity needed."""
    host: str
    height_nm: float
    diameter_nm: float
    injector_height_nm: float
    injector_diameter_nm: float
    barrier_nm: float
    barrier_deep_nm: float
    monolayer_factor: float
    tunnel_ueV: float
    hop_width_meV: float
    distance_nm: float
    holes: int
    U_hh_injector: float
    V_hh: float
    L1: float
    L2: float
    attraction: tuple
    dot: oh.StoredDot                   # B with the scaled energies
    hole_gaps_injector: tuple           # (s-p, p-d), scaled
    injector_B_h: float                 # hole depth of the injector
    injector_lateral_h: float           # lateral confinement energy of that hole (level solver)
    last_electron_room_meV: float
    tunnel_p_ueV: float                 # p level of the injector (lower barrier)
    U_eh_injector: float
    injector_margin0_meV: float         # electron margin of the injector before the Fermi offset is taken off
    line: osm.HopRates
    hop_gap_B_meV: float | None = None  # first hole level of B with the F of its ground level (calculated levels)
    calculated_line_nm: float | None = None  # B with its stored electrons (calculated levels)
    line_drift_meV_per_K: float | None = None  # fall of B's line per kelvin (calculated levels)


def _barrier(t_meV, height, depth, m_dot, m_matrix):
    """Barrier thickness in _B_RANGE_NM with the tunnel coupling t_meV, or None."""
    def miss(b):
        return osm.tunnel_coupling_meV(height, b, depth, m_dot, m_matrix) - t_meV

    lo, hi = _B_RANGE_NM
    if miss(lo) < 0.0 or miss(hi) > 0.0:
        return None
    return float(brentq(miss, lo, hi, xtol=1e-10))


def _half_width(line, sign):
    """Distance from 0 to the point on one side where line.rate falls to half its value at 0."""
    half = 0.5 * line.rate(0.0)
    top = 0.01
    while line.rate(sign * top) > half:
        top *= 1.3
        if top > 1000.0:
            raise ValueError("the hop line does not fall to half of its maximum")
    return float(brentq(lambda x: line.rate(sign * x) - half, 0.0, top, xtol=1e-10))


def pair_of(em, rt, p, T_K: float, material_kind: str) -> Geometry:
    """Geometry and energies of the two dots from the plan inputs `p`. Needs no cavity mode."""
    T = float(T_K)
    solved = em.solved
    if solved is None or not solved.shells:
        _refuse("needs an InAs dot with calculated levels (material inas_inalas_inp or inas_inp_solved), not "
                f"{material_kind}")
    E = solved.energies
    if not E:
        _refuse(solved.error or "the level solver gives no energies for this dot")
    gaps = solved.shells
    for name, shell in (("D_e", "p"), ("D_h", "p"), ("D_e2", "d"), ("D_h2", "d")):
        if gaps.get(name) is None:
            _refuse(f"the dot has no bound {shell} shell")

    host = solved.host
    h_B, h_A, d_A = float(solved.height_nm), float(p["injector_height_nm"]), float(p["injector_diameter_nm"])
    calculated = solved.calculated is not None
    stored_B = int(p["stored"])
    hole_levels, hop_gap_B, line_nm, drift, factors = (), None, None, None, None
    if calculated:
        # [DR] both dots from the calculated levels: no lens correction, no factor on the hole gaps
        sb, ga = float(p["injector_sb"]), float(p["injector_ga"])
        spec_A = ("InGaAsSb", ga, sb) if ga > 0.0 else ("InAsSb", sb) if sb > 0.0 else "InAs"
        try:
            dk = disk_levels.disk_dot(host, solved.dot_spec, h_B, float(solved.diameter_nm), T, stored_B)
            inj = disk_levels.disk_dot(host, spec_A, h_A, d_A, T, 0)
        except ValueError as exc:
            _refuse(f"the levels of the two dots cannot be solved: {exc}")
        if dk.D_h_meV is None or dk.D_h2_meV is None or inj.D_h_meV is None:
            _refuse("a dot has too few bound hole levels")
        if dk.D_e_meV is None or dk.D_e2_meV is None:
            _refuse("the dot has no bound p or d shell for electrons")
        E = {**E, "B_e": dk.B_e_meV, "B_h": dk.B_h_meV}
        gaps = {"D_e": dk.D_e_meV, "D_e2": dk.D_e2_meV}
        U = {"U_ee": dk.U_ee_meV, "U_eh": dk.U_eh_meV, "U_hh": dk.U_hh_meV}
        factors = dk.factors
        U_hh_A, U_eh_A = inj.U_hh_meV, inj.U_eh_meV
        D_h, D_h2 = dk.D_h_meV, dk.D_h2_meV
        D_h_A = inj.D_h_meV
        D_h2_A = inj.D_h2_meV if inj.D_h2_meV is not None else 1.2 * inj.D_h_meV                # [E]
        hole_levels = tuple(gap for gap, _ in dk.hole_levels_meV[1:])
        hop_gap_B = dk.D_h_same_F_meV if dk.D_h_same_F_meV is not None else hole_levels[-1]
        line_nm = dk.line_nm
        material_A = disk_levels.dot_material(spec_A, T)
        drift = disk_levels.line_drift_meV_per_K(host, solved.dot_spec, h_B, float(solved.diameter_nm), T, stored_B)
        pull = -float(p["counter_field_kVcm"])           # negative: holes are pushed from B to A (disk_levels)
        B_h_A, B_e_A = inj.B_h_meV, inj.B_e_meV
        # [DR, A] lateral confinement energy of a Gaussian hole orbital of the calculated rms radius
        g1_A, g2_A = material_A.p["g1"], material_A.p["g2"]
        E_h_r = 2.0 * 38.09982 * (g1_A + g2_A) / inj.r_h_nm**2
    else:
        try:
            la = dot_levels.inas_levels(host, h_A, d_A, T)
            pa = ts.dot_params_from_levels(la)
            ga = dot_levels.shell_gaps(la)
        except ValueError as exc:
            _refuse(f"the levels of the injector dot cannot be solved: {exc}")

        s, f = float(p["lens_share"]), float(p["hole_gap_factor"])
        U = {n: E[n] * (1.0 + k * s) for n, k in _LENS.items()}
        U_hh_A = pa.U_hh * (1.0 + _LENS["U_hh"] * s)
        U_eh_A = pa.U_eh * (1.0 + _LENS["U_eh"] * s)
        D_h, D_h2 = f * gaps["D_h"], f * gaps["D_h2"]
        D_h_A = f * ga["D_h"]
        D_h2_A = f * (ga["D_h2"] if ga["D_h2"] is not None else 1.2 * ga["D_h"])                 # [E]
        masses = la.masses["m_hz_dot"], la.masses["m_hz_matrix"]
        B_h_A, B_e_A, E_h_r = pa.B_h, pa.B_e, la.E_h_r
    stored, n = int(p["stored"]), 2 if p["holes"] == "two" else 1
    hop_ps = float(p["hop_ps"])
    linewidth_ueV = _HBAR_UEV_NS * float(rt.gamma_star_ns)

    height = 0.5 * (h_A + h_B)
    depth = 0.5 * (B_h_A + E["B_h"])
    b_range = disk_levels._BARRIER_RANGE_NM if calculated else _B_RANGE_NM
    try:
        b = _B_START_CALC_NM if calculated else _B_START_NM
        for _ in range(4):                  # the line depends on the centre distance, which depends on the barrier
            distance = 0.5 * h_B + b + 0.5 * h_A
            line = oh.hole_line(T, linewidth_ueV, float(p["extra_width_meV"]), distance_nm=distance,
                                e14=oh.HOST_E14.get(host, 0.045))
            t = math.sqrt(1.0 / (hop_ps * line.rate(0.0) * n))                   # [DR] either hole can hop
            if calculated:                                                       # [DR] four-band holes
                found = disk_levels.barrier_for_coupling(host, solved.dot_spec, h_B, float(solved.diameter_nm), spec_A,
                                                         h_A, d_A, T, t, stored_B, pull, n)
                b, monolayer = found if found is not None else (None, None)
            else:
                b = _barrier(t, height, depth, *masses)
            if b is None:
                _refuse(f"no barrier between {b_range[0]:g} and {b_range[1]:g} nm gives a hop of "
                        f"{hop_ps:g} ps")
        if calculated:
            deep, t_p = None, _P_OVER_S * t                                      # [DR]
        else:
            deep = _barrier(t, height, depth + _DEEPER_MEV, *masses)
            t_p = (t * osm.tunnel_coupling_meV(height, b, max(depth - D_h_A, 1.0), *masses)
                   / osm.tunnel_coupling_meV(height, b, depth, *masses))
            monolayer = (osm.tunnel_coupling_meV(height, b, depth, *masses)
                         / osm.tunnel_coupling_meV(height, b + _MONOLAYER_NM, depth, *masses)) ** 2
        width = _half_width(line, 1.0) + _half_width(line, -1.0)
        dot = oh.StoredDot(stored=stored, D_e_meV=gaps["D_e"], D_e2_meV=gaps["D_e2"], D_h_meV=D_h,
                           D_h2_meV=D_h2, U_ee_meV=U["U_ee"], U_eh_meV=U["U_eh"], U_hh_meV=U["U_hh"],
                           hole_levels_meV=hole_levels, factors=factors)
        if calculated:                  # [DR] from the solved states of the two dots
            V_hh, *attraction = disk_levels.pair_energies(host, solved.dot_spec, h_B, float(solved.diameter_nm), spec_A,
                                                          h_A, d_A, T, distance)
            attraction = tuple(attraction)
        else:
            V_hh = oh.pair_energy(U_hh_A, U["U_hh"], distance)
            attraction = oh.attraction(dot, distance, U_hh_A)
    except ValueError as exc:
        if str(exc).startswith("one-hole source:"):
            raise
        _refuse(f"the dot pair cannot be built: {exc}")
    L1 = U_hh_A - V_hh
    # [DR] the energy of the last p electron of six is D_e + U_ee (2 sp + 3 pp): two s and three p electrons before it;
    # 25/8 with the oscillator values
    last_p = 25.0 / 8.0 if factors is None else 2.0 * factors.sp + 3.0 * factors.pp
    room = (E["B_e"] - gaps["D_e"] - last_p * U["U_ee"]) if stored == 6 else E["B_e"] - U["U_ee"]     # [DR]
    # [DR] the resonance of the hole hop fixes how far the injector is shifted against the dot; an electron entering A
    # feels the last prepared holes and the charge of the dot
    if stored == 6:
        V_last, mu_N = attraction[1], gaps["D_e"] + last_p * U["U_ee"]
        W = 2.0 * U["U_eh"] + 4.0 * oh._attraction_B(dot)[1]
    else:
        V_last, mu_N = attraction[0], U["U_ee"]
        W = 2.0 * U["U_eh"]
    margin0 = (E["B_e"] + E["B_h"]) - (B_e_A + B_h_A) + (n - 1) * L1 + W - n * (U_eh_A - V_last) - mu_N
    return Geometry(
        host=host, height_nm=h_B, diameter_nm=float(solved.diameter_nm), injector_height_nm=h_A,
        injector_diameter_nm=d_A, barrier_nm=b, barrier_deep_nm=float("nan") if deep is None else deep,
        monolayer_factor=float(monolayer), tunnel_ueV=1000.0 * t, hop_width_meV=width, distance_nm=distance, holes=n,
        tunnel_p_ueV=1000.0 * t_p,
        U_hh_injector=U_hh_A, V_hh=V_hh, L1=L1, L2=L1 + U["U_hh"] - V_hh, attraction=attraction, dot=dot,
        hole_gaps_injector=(D_h_A, D_h2_A), injector_B_h=float(B_h_A),
        injector_lateral_h=float(E_h_r), last_electron_room_meV=float(room),
        U_eh_injector=U_eh_A, injector_margin0_meV=float(margin0), line=line, hop_gap_B_meV=hop_gap_B,
        calculated_line_nm=line_nm, line_drift_meV_per_K=drift)


# ------------------------------------------------------------------ resolve
def resolve(plan: DrivePlan, em, rt, T_K: float, material_kind: str, gamma_T_model=None) -> DrivePlan:
    """Fill a one-hole plan with the geometry and the cavity numbers; identity for any other plan.
    Raises SolverUnavailable (a ValueError) where the model has no number."""
    p = plan.inputs.get("onehole")
    if p is None or "onehole_resolved" in plan.inputs:
        return plan
    mirrored = p.get("output", "width") == _ARM
    if mirrored and p["gate"] != "real":
        _refuse("drive.output = \"mirror arm\" is calculated only with the real gate: set drive.gate = \"real\"")
    geometry = pair_of(em, rt, p, T_K, material_kind)
    if not (rt.kappa_ns is not None and rt.kappa_ns > 0.0 and float(rt.g_ns) > 0.0):
        _refuse("the structure has no cavity mode; choose a structure with a coupling g and a width kappa")
    if abs(float(rt.detuning_ueV)) > _MAX_DETUNING_UEV:
        _refuse(f"the structure's cavity detuning is {float(rt.detuning_ueV):.4g} ueV; the model's fixed line width is not "
                f"trusted beyond {_MAX_DETUNING_UEV:g} ueV, where phonon side bands decide")
    width_open = _HBAR_UEV_NS * float(rt.kappa_ns)
    Q = float(p["Q_closed"])
    loss = 1000.0 * float(em.E_X_meV) / Q                        # ueV
    if p["gate"] == "real":
        loss += gc.donor_loss_ueV(float(p["donors_cm2"]), float(p["gate_donors_cm2"]))
    out = width_open - loss
    if not mirrored and not out > 0.0:
        _refuse(f"the output is not positive: the open cavity width {width_open:.4g} ueV is not above the closed-cavity "
                f"loss E_X / Q_closed = {loss:.4g} ueV; raise drive.Q_closed or widen the cavity")
    resolved = {"geometry": geometry, "g_ueV": _HBAR_UEV_NS * float(rt.g_ns), "kappa_out_ueV": out, "loss_ueV": loss,
                "material_kind": material_kind, "linewidth_ueV": _HBAR_UEV_NS * float(rt.gamma_star_ns),
                "gamma_T_model": gamma_T_model}
    if mirrored:
        resolved.update(_through_arm(p, resolved["g_ueV"], loss))
    return replace(plan, inputs={**plan.inputs, "onehole_resolved": resolved})


# ------------------------------------------------------------------ output through the arm
def _through_arm(p, g_ueV, loss_ueV):
    """What the output through the mirror arm changes in the resolved numbers: width, leak, loss and coupling."""
    try:
        arm = mo.MirrorArm(coupling_ueV=float(p["arm_coupling_ueV"]), round_trip_ps=float(p["arm_round_trip_ps"]),
                           loss=float(p["arm_loss"]), swing=float(p["arm_swing"]), chip_mirror=float(p["chip_mirror"]),
                           chip_phase=float(p["chip_phase"]), ramp_ps=float(p["open_rise_ps"]),
                           feed_ps=float(p["arm_feed_ps"]))
        shut, open_ = mo.closed(arm, loss_ueV), mo.opened(arm)
    except ValueError as exc:
        _refuse(f"the output through the mirror arm cannot be computed: {exc}")
    added = max(shut.added_loss_ueV, 0.0)
    return {"arm": arm, "arm_closed": shut, "arm_open": open_, "cavity_g_ueV": g_ueV, "cavity_loss_ueV": loss_ueV,
            "g_ueV": g_ueV * math.sqrt(shut.share), "kappa_out_ueV": open_.width_ueV, "loss_ueV": loss_ueV + added,
            "leak_ueV": shut.leak_ueV}


# ------------------------------------------------------------------ the real gate
def _lever(p, g):
    """Move of the electron level of B per meV of the gate level: entered, or (0) from the layer geometry."""
    return float(p["electron_lever"]) or gc.N_LAYER_NM / g.distance_nm


def _gate_cycle(r, p, em, rt, T, z, step_ps, open_ps, removal_ps=0.0, step_gain=0.0):
    """(gate_clock.run, hop line) for this device: hole line with the two charge layers of the stack, thermal electrons
    of B. removal_ps: the gate_clock removal phase, at removal_gain_meV, after the open output (used when the output
    closes)."""
    g = r["geometry"]
    dot, eps = g.dot, 14.0
    width_ueV = r["linewidth_ueV"]
    height = 0.5 * (g.injector_height_nm + g.height_nm)
    d = g.distance_nm
    cloud = osm.lateral_width_nm(g.U_hh_injector, height, eps)
    layers = ((gc.layer(gc.N_LAYER, eps), d + gc.N_LAYER_NM, gc.N_LAYER_NM),
              (gc.layer(gc.WELL_HOLES, eps), gc.WELL_HOLES_NM, gc.WELL_HOLES_NM + d))
    sink = gc.sink_density(cloud, height, layers, T, float(p["layer_sink"]))
    density, mass = gc.WELL_HOLES[:2]
    depth = float(p["fill_depth_meV"])                  # 0: the gate cycle puts the level where it loads best
    V, pull = g.attraction, oh._attraction_B(dot)
    pulls, seventh, eighth, counted = (1, 2), float(p["seventh_meV"]), 0.52 * dot.U_ee_meV, {}                # [DR]
    if dot.factors is not None:         # calculated levels: distances, places and the pull of one hole in A [DR]
        six, f = dot.stored == 6, dot.factors
        pulls = (1, 2) if six else (0, 1)               # shell of the last and of the next electron: p, d or s, p
        last, full, nxt = ((2, 3, 0), (2, 4, 0), (2, 4, 1)) if six else ((1, 0, 0), (2, 0, 0), (2, 1, 0))
        seventh = sum(k * oh._energy(dot, None, c, oh._G) for k, c in ((1, nxt), (-2, full), (1, last)))
        eighth = (f.dd if six else f.pp) * dot.U_ee_meV
        counted = {"places": (4 if six else 2, 4), "hole_pull": (V[pulls[0]], V[pulls[1]]),
                   "above_meV": float(p["fermi_offset_meV"])}
    gap_B = dot.D_h_meV if g.hop_gap_B_meV is None else g.hop_gap_B_meV
    dots = gc.Dots(
        carriers=g.holes, U_A_meV=g.U_hh_injector, gap_A_meV=g.hole_gaps_injector[0], gap_B_meV=gap_B,
        dgap_meV=g.hole_gaps_injector[0] - gap_B, U_BB_meV=dot.U_hh_meV, V_AB_meV=g.V_hh,
        tunnel_meV=g.tunnel_ueV * 1e-3, tunnel_p_meV=g.tunnel_p_ueV * 1e-3,
        line=gc.hole_line(T, width_ueV, float(p["extra_width_meV"]), d, sink, e14=oh.HOST_E14.get(g.host, 0.045)),
        optical=osm.hop_rates(em.phonon, T, width_ueV, 0.1, 5.0, phonon_factor=1.0),
        g_ueV=r["g_ueV"], line_weight=z, loss_ueV=r["loss_ueV"], distance_nm=d,
        stored=gc.electron_store(T, _lever(p, g), *(pull[k] - V[k] for k in pulls), seventh, eighth, **counted),
        six_index=1 if dot.stored == 6 else None,
        leak_ueV=r.get("leak_ueV", float(p["leak_ueV"])), out_ueV=r["kappa_out_ueV"],
        over_barrier=gc.over_barrier_rates(T, g.injector_B_h, g.injector_lateral_h, g.U_hh_injector,
                                           g.hole_gaps_injector[0]),
        contact=gc.Contact(fill_fermi_meV=ir.fermi_level_meV(density * float(p["fill_share"]), mass, T),
                           rest_fermi_meV=-float(p["depletion_meV"]),
                           rest_first_meV=min(_WELL_EDGE_MEV, -float(p["wait_depth_meV"]) - g.U_hh_injector),
                           mass_ratio=_WELL_MASS_RATIO,
                           fill_first_meV=-depth - g.U_hh_injector if depth > 0.0 else None),
        lifetime_ns=1.0 / (em.gamma0_ns + em.k_nr_ns))
    gate = gc.Gate(fill_ps=float(p["fill_ps"]), wait_ps=float(p["wait_ps"]), rc_ps=float(p["gate_rc_ps"]),
                   fill_gain_meV=float(p["fill_gain_meV"]), wait_gain_meV=float(p["wait_gain_meV"]),
                   fill_contact_ps=float(p["fill_contact_ps"]), escape_per_ns=float(p["escape_per_ns"]),
                   off_line_life_ns=float(p["off_line_life_ns"]))
    return gc.run(dots, gate, T, step_ps, open_ps, open_gain=float(p["open_gain_meV"]),
                  dipole_nm=float(p["dipole_nm"]), removal_ps=removal_ps,
                  removal_gain=float(p["removal_gain_meV"]), step_gain=step_gain), dots.line


# ------------------------------------------------------------------ solver
class OneHoleSolver(Solver):
    name = "onehole"
    label = "One hole per cycle"
    summary = ("Clock cycle of the one-hole source: loading of the injector, hole hop, electron contact and "
               "relaxation, closed cavity, opening and removal step; the overlap from the first-order coherence.")

    def supports(self, plan, em, rt):
        if "onehole_resolved" not in plan.inputs:
            return False, "only resolved one-hole plans (drive electrical_one_hole)"
        return True, ""

    def run(self, plan, em, rt):
        r = plan.inputs["onehole_resolved"]
        p = plan.inputs["onehole"]
        g = r["geometry"]
        dot, n = g.dot, g.holes
        T = float(plan.inputs["T_K"])
        kT = ts.KB_MEV_K * T
        g_ueV, out, loss = r["g_ueV"], r["kappa_out_ueV"], r["loss_ueV"]
        leak, rise = r.get("leak_ueV", float(p["leak_ueV"])), float(p["open_rise_ps"])
        arm = r.get("arm")
        hold, removal = float(p["hold_ps"]), float(p["removal_ps"])
        if arm is not None:                      # the store opens later and faster than the drive turns the phase
            delay, rise = mo.opening(arm)
            hold += delay
        depletion, hop_ps = float(p["depletion_meV"]), float(p["hop_ps"])
        offset, step_in = float(p["fermi_offset_meV"]), float(p["step_ps"])
        g1, gap2 = g.hole_gaps_injector
        U_A = g.U_hh_injector
        real_gate = p["gate"] == "real"
        open_gain, removal_gain = float(p["open_gain_meV"]), float(p["removal_gain_meV"])
        window, closing = float(p["open_ps"]), float(p["close_ps"])
        if real_gate and open_gain < _OPEN_MIN_MEV:
            _refuse(f"drive.open_gain_meV = {open_gain:g} is below {_OPEN_MIN_MEV:g}: lower levels have not been "
                    "calculated")
        if real_gate and 0.0 < window < rise:
            _refuse(f"drive.open_ps ({window:g} ps) is the time from the start of the opening until the output starts "
                    f"to close, so it must be at least open_rise_ps ({rise:g} ps); 0 is automatic")
        donors = float(p["donors_cm2"]) if real_gate else 0.0
        gate_donors = float(p["gate_donors_cm2"]) if real_gate else 0.0
        electron_leak = float(p["electron_leak_per_ns"]) if real_gate else 0.0
        if electron_leak > 0.0 and dot.stored == 2:
            _refuse("drive.electron_leak_per_ns must be 0 with two stored electrons: the leak takes an electron out of "
                    "the p shell, which such a dot does not keep filled")
        lever = _lever(p, g)
        if donors > 0.0 or gate_donors > 0.0:
            levels = [float(p["fill_gain_meV"]), 0.0, open_gain]
            if float(p["wait_ps"]) > 0.0:
                levels.append(float(p["wait_gain_meV"]))
            if window > 0.0 and removal > 0.0:
                levels.append(removal_gain)
            low, high = min(levels), max(levels)
            if donors > 0.0 and gc.layer_electrons(donors, low, g.distance_nm) < gc.LEAST_ELECTRONS_CM2:
                _refuse(f"drive.donors_cm2 = {donors:g}: the doped layer behind the dots runs empty at the level of "
                        f"{low:g} meV (fewer than {gc.LEAST_ELECTRONS_CM2:g} electrons per cm2 left); the lowest level "
                        f"this doping allows is {gc.lowest_level_meV(donors, g.distance_nm):.3g} meV")
            if (gate_donors > 0.0
                    and gc.gate_layer_electrons(gate_donors, high, g.distance_nm) < gc.LEAST_ELECTRONS_CM2):
                _refuse(f"drive.gate_donors_cm2 = {gate_donors:g}: the doped gate layer runs empty at the level of "
                        f"{high:g} meV (fewer than {gc.LEAST_ELECTRONS_CM2:g} electrons per cm2 left); the highest "
                        f"level this doping allows is {gc.highest_level_meV(gate_donors, g.distance_nm):.3g} meV")
            slowest_rc, slow_level = max((gc.gate_time_ps(E, g.distance_nm, donors, gate_donors), E) for E in levels)
        # the photon's dephasing follows the rates passed in (setup.hom_fast_fraction); the hop keeps the resolved width
        width_ueV = _HBAR_UEV_NS * float(rt.gamma_star_ns)
        detuning = float(rt.detuning_ueV)          # dot minus mode, ueV
        try:
            z = oh.phonon_factor(em.phonon, T, width_ueV, g_ueV)
            storage = oh.Storage(g_ueV=g_ueV, linewidth_ueV=width_ueV, kappa_out_ueV=out, kappa_int_ueV=loss,
                                 leak_ueV=leak, open_rise_ps=rise, lifetime_ns=1.0 / (em.gamma0_ns + em.k_nr_ns),
                                 auger_ps=float(p["auger_ps"]), phonon_factor=z, detuning_meV=detuning * 1e-3)
            t_c = float(p["contact_ps"])
            s_share = float(p["s_fill_share"])
            if s_share < 1.0 and dot.stored == 2:
                _refuse(f"drive.s_fill_share = {s_share:g}: with two stored electrons the s shell is the one the layer "
                        "fills, so it must be 1")
            contact = oh.ElectronContact(fermi_offset_meV=offset, s_ps=t_c / s_share if s_share > 0.0 else 1e9,
                                         p_ps=t_c, d_ps=t_c, relax_ps=float(p["relax_ps"]))
            step = oh.HoleStep(hop_ps=hop_ps, width_meV=g.hop_width_meV, holes=n, attraction_meV=g.attraction,
                               hold_ps=hold, removal_ps=removal)
            step_ps = None if step_in == 0.0 else step_in
            if step_ps is not None and step_ps + hold < 0.0:
                _refuse(f"drive.hold_ps = {hold:g} ps starts the opening {-hold:g} ps before the end of the step, but "
                        f"drive.step_ps = {step_ps:g} ps is shorter than that; lengthen the step or raise hold_ps")
            if offset == 0.0:
                res = oh.best(dot, contact, step, storage, T, step_ps)
            else:
                res = oh.run(dot, contact, step, storage, T, step_ps)
            overlap, light = float("nan"), 0.0
            if res.step_ps > 0.0 and not real_gate:
                overlap, light = oh.overlap(dot, replace(contact, fermi_offset_meV=res.fermi_offset_meV), step, storage,
                                            T, res.step_ps)
            load = oh.loading((0.0, g1, g1 + gap2, g1 + 2.0 * gap2), U_A, T, n)

            # second photon, upper values
            # left_ps: with a negative hold the first hole has also gone for the light that left during the step
            lock = oh.second_hole(g.line, g.L1, g.L2, hop_ps, res.photon_ps + res.left_ps, res.hole_ps)
            if n == 1:
                lock *= _SURPLUS
            well = ir.Reservoir(-depletion, fill_level_meV=_FILL_LEVEL_MEV + U_A, mass_ratio=_WELL_MASS_RATIO)
            levels = ir.places(_WELL_EDGE_MEV, U_A, g1, electrons_left=n - 1,
                               shells=max(1, int((g.injector_B_h - 10.0) / g1)))
            refill = ir.refill_chance(ir.refill_rates(well, levels, g1, T), res.step_ps)
        except ValueError as exc:
            if str(exc).startswith("one-hole source:"):
                raise
            _refuse(str(exc))
        p_second = lock + refill + res.left_after_removal

        p1, p2, g2_sig = oh.count(load.chance * (1.0 - res.in_injector), p_second)
        mean = p1 + 2.0 * p2
        F_counted = (p1 + 4.0 * p2 - mean**2) / mean if mean > 0.0 else float("nan")
        bg = float(plan.inputs.get("bg_frac", 0.0) or 0.0)
        g2 = 1.0 - (1.0 - bg) ** 2 * (1.0 - g2_sig) if bg > 0.0 else g2_sig
        n_ph = load.chance * res.photons

        loaded = load.chance > 0.0
        load_ps = load.time_ps if loaded else 800.0            # the longest loading time the core allows
        tail = _WINDOW * sc.HBAR / (out + loss)
        # the removal cannot start before the step has ended, even if a negative hold has the light out earlier
        cycle_ps = _FILL_PS + load_ps + res.step_ps + max(hold, -(rise + tail)) + rise + tail + removal
        real = release = align = corr = None
        step_gain = 0.0
        fewer = 0.0
        if real_gate:
            align = pa.hole_hop(g, em.solved.energies["B_h"], float(p["counter_field_kVcm"]),
                                float(p["barrier_sheet_cm2"]))
            if p["pair_levels"] == "calculated":
                step_gain = align.mismatch_meV
            # the open level moves the contact's Fermi level and can take stored electrons out of the dot
            fewer = oh.fewer_electrons(dot, step, T, res.fermi_offset_meV + lever * open_gain)
            if dot.stored == 2 and fewer > _MAX_FEWER:
                _refuse(f"drive.open_gain_meV = {open_gain:g}: with two stored electrons {100.0 * fewer:.2g} % of the dots "
                        f"would have no s electron at the open level (at most {100.0 * _MAX_FEWER:g} % is allowed), and "
                        "the model has no state for them; raise drive.open_gain_meV or store six")
            step_real = res.step_ps + gc.EDGE_RC * float(p["gate_rc_ps"])
            if window > 0.0:                    # the output closes: the removal is a phase of its own
                open_ps = max(hold, -(window + closing)) + window + closing
                gate_removal = removal
            else:
                open_ps = max(hold, -(rise + tail)) + rise + tail + removal
                gate_removal = 0.0
            cycle_ps = float(p["fill_ps"]) + float(p["wait_ps"]) + step_real + open_ps + gate_removal
            try:
                real, hop_line = _gate_cycle(r, p, em, rt, T, z, step_real, open_ps, gate_removal, step_gain)
                release = oh.real_release(
                    dot, replace(contact, fermi_offset_meV=res.fermi_offset_meV, leak_per_ns=electron_leak), step,
                    storage, T, step_real, line=hop_line, distance_nm=g.distance_nm, lever=lever,
                    dipole_nm=float(p["dipole_nm"]), wings=oh.phonon_wings(em.phonon, T),
                    # without a wait the step starts from the fill level, as in the gate cycle
                    wait_gain_meV=float(p["wait_gain_meV" if float(p["wait_ps"]) > 0.0 else "fill_gain_meV"]), rc_ps=float(p["gate_rc_ps"]), open_gain_meV=open_gain,
                    tail_ps=tail, open_ps=window, close_ps=closing, removal_gain_meV=removal_gain, step_gain_meV=step_gain)
            except ValueError as exc:
                _refuse(f"the real gate cannot be computed: {exc}")
            if not (math.isfinite(real.ratio) and math.isfinite(real.g2) and math.isfinite(release.light)):
                _refuse(f"the gate cycle stores nothing with the step {step_gain:.3g} meV off resonance")
            if release.late < -_LATE_ROUNDING:
                _refuse(f"the dot takes back more of the stored photon after the step ({-release.late:.2g} of the light, "
                        "net) than it makes late: at this open level the s electron that blocks reabsorption is often "
                        "missing, and the model does not separate the two; raise drive.open_gain_meV or store six")
            light = release.light
            # [DR] the release follows one loaded injector through the real step, so its light counts the loading once
            n_ph = real.loading * release.light
            g2_sig = max(g2_sig, real.g2)
            g2 = 1.0 - (1.0 - bg) ** 2 * (1.0 - g2_sig) if bg > 0.0 else g2_sig
            jitter = float(p["jitter_ps"])
            packet = gc.packet_overlap(jitter, out, loss, rise)
            # [DR] a photon still in the cavity when the output has closed leaks in the next fill, at a random time. A hole
            # left in B is not in this term: the gate cycle carries it through the removal into the next fill and has
            # its light in real.early. Zero when the output stays open.
            nxt = 0.0
            if window > 0.0 and light > 0.0 and leak + loss > 0.0:
                nxt = release.photon_shut * leak / (leak + loss) / light
            # [A] early light and the light of the next cycle are fully distinguishable
            overlap = release.overlap * (1.0 - real.early - nxt) ** 2 * packet
            if step_gain != 0.0 and g2_sig >= 1.0:       # no single photons: there is no overlap of two of them
                overlap = 0.0
            if arm is not None:
                try:
                    corr = mo.correction(arm, mo.Source(
                        hop_ps=hop_ps, g_ueV=r["cavity_g_ueV"] * math.sqrt(z), linewidth_ueV=width_ueV,
                        refill_ps=float(p["relax_ps"] if dot.stored == 6 else p["contact_ps"]), step_ps=step_real,
                        start_ps=float(p["hold_ps"]), loss_ueV=r["cavity_loss_ueV"],
                        lifetime_ps=1000.0 / (em.gamma0_ns + em.k_nr_ns),
                        line_move_ueV=1000.0 * float(p["dipole_nm"]) * open_gain / g.distance_nm,
                        move_ps=float(p["gate_rc_ps"])), open_ps=window, close_ps=closing)
                except ValueError as exc:
                    _refuse(f"the light in the mirror arm cannot be followed: {exc}")
                n_ph *= r["arm_open"].share * corr.photon_ratio
                overlap *= corr.overlap_ratio
                if overlap > 1.0 + 1e-6:
                    _refuse(f"the correction for the mirror arm does not hold for these inputs: it gives an overlap of "
                            f"{overlap:.4g}, above 1")
        pause = (f"pause {hold:g} ps" if hold >= 0.0 else
                 f"opening started {-hold:g} ps before the end of the step")
        period_ps = 1e6 / float(plan.f_rep_MHz)
        dwell_ps = math.exp(min((g.injector_B_h - (n - 1) * U_A) / kT, 690.0))
        x_F = res.fermi_offset_meV
        margin = g.injector_margin0_meV - x_F
        automatic = [name for name, on in (("fermi_offset_meV", offset == 0.0), ("step_ps", step_in == 0.0)) if on]
        lost = 1.0 - res.photons - res.hole_left - res.in_injector

        count_word = "one hole" if n == 1 else "two holes"
        notes = [
            "one-hole: this is a calculation for a device nobody has made; the closed-cavity Q with contacts and the "
            "electrically opened output are assumed",
            f"one-hole: the dot keeps {dot.stored} electrons; the always-on contact moves one electron into a free place "
            f"in {t_c:g} ps",
            f"one-hole: a p electron drops into an empty s place in {float(p['relax_ps']):g} ps (4 ps comes from one "
            "measured line width of a GaAs-based dot, Loebl et al., arXiv:1810.00891)",
            f"one-hole: the chance that exactly {dot.stored} electrons are there at the start is {res.p_target:.3f}",
            f"one-hole: the Fermi level lies {x_F:.3g} meV above the last stored electron, in a window of "
            f"{res.window_meV:.3g} meV up to the next one",
            f"one-hole: a barrier of {g.barrier_nm:.3g} nm between the dots gives the hop of {hop_ps:g} ps",
            f"one-hole: one more atomic layer of barrier slows the hop {g.monolayer_factor:.3g} times",
            *([] if g.line_drift_meV_per_K is not None else [       # calculated levels: no figure for deeper wells
                (f"one-hole: with wells 200 meV deeper the barrier would be {g.barrier_deep_nm:.3g} nm; published band "
                 "steps differ by up to 200 meV, so both figures are given") if math.isfinite(g.barrier_deep_nm) else
                ("one-hole: with wells 200 meV deeper no barrier between 0.5 and 15 nm gives this hop; published band "
                 "steps differ by up to 200 meV")]),
            (f"one-hole: the injector holds exactly {count_word} in {load.chance:.3f} of the cycles after a loading "
             f"time of {load.time_ps:.3g} ps; holes beyond that number leave through the band edge of the emptied well")
            if loaded else
            f"one-hole: the injector cannot be loaded with exactly {count_word} within 800 ps",
            (f"one-hole: the second hole is held back by {g.L1:.3g} meV after the first has hopped and "
             f"{g.L2:.3g} meV before; it hops as well with a chance of {lock:.2g}") if n == 2 else
            f"one-hole: one hole is prepared, so there is no second hole; a surplus hole of the loading hops with a "
            f"chance of {lock:.2g}",
            (f"one-hole: the third terminal empties the injector's well to {depletion:g} meV below its band edge; the "
             f"injector refills during the step with a chance of {refill:.2g}") if depletion >= 0.0 else
            (f"one-hole: the well stays full (depletion {depletion:g} meV), as with two terminals; the injector refills "
             f"during the step with a chance of {refill:.2g}, and g2 rises to {g2_sig:.2g}"),
        ]
        if real is None:
            notes.append(
                (f"one-hole: the removal step lowers the chance of a hole left in the dot from {res.hole_left:.2g} to "
                 f"{res.left_after_removal:.2g}; its light comes later than the photon and has to be cut off by time")
                if removal > 0.0 else
                (f"one-hole: without a removal step the hole left in the dot ({res.left_after_removal:.2g}) makes a "
                 "photon in the next cycle; g2 includes it"))
        else:               # the removal of the perfect gate does not apply
            if window > 0.0 and removal > 0.0:
                how = f"after the output has closed there is a removal phase of {removal:g} ps"
            elif removal > 0.0:
                how = (f"with open_ps = 0 there is no removal phase: removal_ps = {removal:g} ps only keeps the output "
                       "open longer")
            else:
                how = "there is no removal (removal_ps = 0)"
            notes.append(f"one-hole: real gate: {how}; a hole is left in the dot at the end of the cycle with a chance "
                         f"of {release.hole_left:.2g}")
        calc = em.solved.calculated
        if calc is None:
            notes.append("one-hole: the dot levels are taken from a simple model with a fixed electron mass; choose "
                         "calculated levels to test this dot")
        else:
            notes.append(f"one-hole: the levels of both dots are calculated (electron mass that grows with the energy, "
                         f"four-band holes); the lens share and the factor on the hole gaps are not used. The line of "
                         f"the dot with {dot.stored} stored electrons is at {g.calculated_line_nm:.0f} nm")
            notes.append("one-hole: the barrier comes from four-band holes; a calculation of this kind with both dots in "
                         "one Hamiltonian gives 0.35 meV where 0.42 meV was measured for InAs/GaAs pairs with a 6 nm "
                         "barrier (Bracker et al., Appl. Phys. Lett. 89, 233110 (2006), Fig. 4); plan a growth series "
                         "from 7 to 10 nm")
            notes.append("one-hole: this calculation puts the cavity on the line of the dot at the entered temperature; "
                         f"the line moves by about {g.line_drift_meV_per_K:.2g} meV per K here, so one cavity serves "
                         "one temperature")
            if calc.stored != dot.stored:
                notes.append(f"one-hole: the emitter's line was calculated with {calc.stored} stored electrons, the "
                             f"drive keeps {dot.stored}; set the electrons of the line to match")
        if g.host == "InAlAs":
            notes.append("one-hole: the injector must lie under the dot. On InP(001) wafers InAs layers separated by "
                         "InAlAs have grown staggered instead of above each other (Li et al., Appl. Phys. Lett. 80, "
                         "1367 (2002), abstract); with InP spacers they align (Gendry et al., IPRM 2001, abstract). "
                         "Possible ways out, not calculated here: both dots in one droplet-etched hole, or a thin InP "
                         "layer between them.")
        if dot.stored == 6 and g.host == "InP":
            notes.append(f"one-hole: the level solver's band step holds the sixth electron "
                         f"{g.last_electron_room_meV:.0f} meV deep; with the lowest published step it is not bound; "
                         "In0.52Al0.48As holds it")
        if abs(detuning) > 0.0:
            notes.append(f"one-hole: the dot's line lies {detuning:+.4g} ueV from the cavity; the photon keeps the "
                         "cavity's frequency, the dot fills the cavity more slowly")
        if step_in == 0.0 and res.step_ps >= _MAX_STEP_PS:
            notes.append(f"one-hole: the chosen step length is at its limit of {_MAX_STEP_PS:g} ps; a longer step could "
                         "give more photons")
        if lost > 0.1:
            notes.append(f"one-hole: more than one tenth of the photons are lost in the cavity ({lost:.3f} per cycle); "
                         "raise drive.Q_closed")
        if arm is not None:
            notes.append("one-hole: output through a mirror arm: the cavity sits beside a guide; one side of it ends in a "
                         "mirror after an arm whose phase electrons switch, the other leads to the chip through a partial "
                         "mirror. The run time of the light in the arm is counted. The phase of the arm has to be set for "
                         "every device; nobody has built this. All of it is calculated")
            notes.append(f"one-hole: mirror arm: drive.leak_ueV and the width of the structure's cavity are not used; the "
                         f"closed arm leaks {leak:.3g} ueV and the open one gives a width of {out:.3g} ueV")
        if bg > 0.0:
            notes.append("one-hole: bg_frac: g2 = 1 - rho^2 (1 - g2_signal), rho = 1 - bg_frac; overlap and n_ph are "
                         "the signal-only values [A]")

        if real is not None:
            notes.append(f"one-hole: real gate: the injector holds {count_word} at the step in {real.loading:.3f} of "
                         f"the cycles, and one loaded injector followed through the real step sends {release.light:.3f} "
                         "photons through the output; the photon number is the product of the two")
            notes.append(f"one-hole: real gate: at the opening the gate cycle holds {real.ratio:.3f} of the photons it "
                         f"holds with a perfect gate; g2 {real.g2:.3g} counts carriers that hopped early. The loading "
                         "time of the notes above belongs to the perfect gate")
            if electron_leak > 0.0:
                notes.append(f"one-hole: real gate: {electron_leak:g} electrons per ns leave a full p shell of the dot "
                             "in the release; the contact puts them back")
            notes.append(f"one-hole: real gate: {real.early:.3f} of the light leaves through the closed output during "
                         "fill and wait; g2 counts it and the overlap is multiplied by (1 - that share)^2")
            notes.append(f"one-hole: real gate: the lines of the dot move by the change of the field times a dipole length "
                         f"of {float(p['dipole_nm']):g} nm, an estimate; the overlap depends on it")
            if fewer > _MAX_FEWER:
                notes.append(f"one-hole: real gate: at the open level {100.0 * fewer:.2g} % of the dots would lose their "
                             "s electrons or more than two p electrons if the gate stayed there (thermal numbers of the "
                             "contact); the release follows these states")
            notes.append(f"one-hole: real gate: {max(release.late, 0.0):.3f} of the light is made after the step, while "
                         f"the gate moves the line of the dot by only a few meV; the overlap counts it. A hole is left in the "
                         f"dot with a chance of {release.hole_left:.2g} at the end of the release, and the dot holds "
                         f"{dot.stored} electrons for {release.six_open:.2g} of the open phase")
            if window > 0.0:
                notes.append(f"one-hole: real gate: the output is open for {window:g} ps and closes in {closing:g} ps; "
                             f"what is then left in the dot or cavity leaks in the next cycle, a share of {nxt:.2g} of "
                             "the light")
            if width_ueV > _WIDE_LINE_UEV:
                notes.append(f"one-hole: the line is {width_ueV * 1e-3:.3g} meV wide: the overlap is then an upper value "
                             "(compared with the exact phonon calculation it is 0.02 too high at 0.5 meV and 0.09 at "
                             "1.2 meV)")
            notes.append("one-hole: " + gc.jitter_note(jitter, out, loss, rise))
            if p["pair_levels"] == "calculated":
                notes.append(f"one-hole: real gate: step level {step_gain:.3g} meV off resonance from the calculated "
                             "balance")
            elif abs(align.mismatch_meV) > _PAIR_NOTE_MEV:
                notes.append("one-hole: the levels of the two dots are taken to line up at the step; for these dots and "
                             f"this field a simple balance finds them {abs(align.mismatch_meV):.3g} meV apart (error "
                             f"about {pa.ERROR_MEV:g} meV)")
            if donors > 0.0 and gate_donors == 0.0:
                left_open = gc.layer_electrons(donors, open_gain, g.distance_nm)
                notes.append(f"one-hole: doped layer behind the dots: {left_open:.2g} electrons per cm2 are left while the "
                             f"output is open, and its time constant there is {gc.layer_rc_ps(left_open):.3g} ps; the "
                             f"closed cavity loses {gc.donor_loss_ueV(donors):.2g} ueV more through the donors")
            if gate_donors > 0.0:
                behind = (f"{gc.layer_electrons(donors, open_gain, g.distance_nm):.2g} electrons per cm2 are left behind "
                          "the dots and " if donors > 0.0 else "")
                notes.append(f"one-hole: doped layers: while the output is open {behind}"
                             f"{gc.gate_layer_electrons(gate_donors, open_gain, g.distance_nm):.2g} electrons per cm2 "
                             "are left in the gate layer, and the time constant there is "
                             f"{gc.gate_time_ps(open_gain, g.distance_nm, donors, gate_donors):.3g} ps; the closed "
                             f"cavity loses {gc.donor_loss_ueV(donors, gate_donors):.2g} ueV more "
                             "through the donors")

        reasons = []
        if not loaded:
            reasons.append(f"one-hole: the injector cannot be loaded with exactly {count_word} within 800 ps")
        if real is not None and not real.loading >= 0.1:
            reasons.append(f"one-hole: the injector cannot be loaded at this temperature or setting (it holds its "
                           f"{count_word} in {real.loading:.3g} of the cycles; at least 0.1 is needed)")
        if real is not None and not real.g2 < 0.5:
            reasons.append(f"one-hole: this is no single-photon source: the g2 of the gate cycle is {real.g2:.3g} (below "
                           f"0.5 is needed); {real.early:.3g} of the light leaves through the closed output before the step")
        if (donors > 0.0 or gate_donors > 0.0) and slowest_rc > float(p["gate_rc_ps"]):
            which = ("the doped layer behind the dots makes the gate slower than entered: its" if gate_donors == 0.0
                     else "the doped gate layer makes the gate slower than entered: its" if donors == 0.0
                     else "the two doped layers make the gate slower than entered: their")
            reasons.append(f"one-hole: {which} time "
                           f"constant at {slow_level:g} meV is {slowest_rc:.3g} ps, longer than gate_rc_ps = "
                           f"{float(p['gate_rc_ps']):g} ps")
        if cycle_ps > period_ps:
            shown = (f"output open {window:g} ps and closing {closing:g} ps" if real is not None and window > 0.0
                     else f"opening {rise:g} ps, counting window {tail:.3g} ps")
            reasons.append(f"one-hole: the clock cycle ({cycle_ps:.4g} ps: " +
                           (f"fill {_FILL_PS:g} ps, loading {load_ps:.4g} ps, step {res.step_ps:g} ps" if real is None
                            else f"fill {float(p['fill_ps']):g} ps, wait {float(p['wait_ps']):g} ps, step "
                                 f"{step_real:g} ps") +
                           f", {pause}, {shown} and removal {removal:g} ps) "
                           f"is longer than the period ({period_ps:.4g} ps) at f_rep_MHz = {plan.f_rep_MHz:g}")
        if g.last_electron_room_meV - x_F < 3.0 * kT:
            reasons.append(f"one-hole: the last stored electron has {g.last_electron_room_meV - x_F:.3g} meV of room "
                           f"below the barrier edge after the Fermi offset, less than 3 kT ({3.0 * kT:.3g} meV at "
                           f"{T:g} K)")
        if margin < 5.0 * kT:
            reasons.append(f"one-hole: electrons enter the injector: its empty electron level lies only {margin:.3g} "
                           f"meV above the Fermi level of the n-type layer ({5.0 * kT:.3g} meV needed); use a flatter "
                           "injector")
        if dwell_ps < load_ps + res.step_ps:
            reasons.append(f"one-hole: the holes waiting in the injector escape over the barrier (dwell time "
                           f"{dwell_ps:.3g} ps < loading and step {load_ps + res.step_ps:.3g} ps at {T:g} K)")
        if n == 2 and g.L1 < 3.0 * g.hop_width_meV:
            reasons.append(f"one-hole: L1 = {g.L1:.3g} meV is below three hop widths "
                           f"({3.0 * g.hop_width_meV:.3g} meV): the second hole is not locked out")
        if step_gain != 0.0 and g2_sig >= 1.0:
            reasons.append(f"one-hole: with the step {step_gain:.3g} meV off resonance this is no single-photon source "
                           f"(g2 {g2_sig:.3g}); the overlap is given as 0")
        wide = materials.width_note(r["material_kind"], r.get("gamma_T_model"), T)
        if wide:
            notes.append("one-hole: " + wide)
        curve_name = turnstile_drive._WIDTH_CURVES.get(r["material_kind"])
        fwhm = HBAR_MEV_NS * float(rt.gamma_star_ns)
        if curve_name is not None and T > 60.0:
            curve = ts.linewidth_meV(curve_name, T)
            if r["linewidth_ueV"] * 1e-3 < 0.5 * curve:
                reasons.append(f"one-hole: the engine linewidth {fwhm:.3g} meV at {T:g} K is below half the "
                               f"{curve_name} linewidth curve ({curve:.3g} meV); set material.gamma_T_model = "
                               "\"lo_phonon\" with material.b_LO_meV, or enter the measured width")
        if not math.isfinite(g2_sig) or not math.isfinite(overlap):
            reasons.append("one-hole: no photons, g2 and the overlap are undefined")

        info = dict(
            stored=dot.stored, holes=n, height_nm=g.height_nm, diameter_nm=g.diameter_nm,
            injector_height_nm=g.injector_height_nm, injector_diameter_nm=g.injector_diameter_nm, host=g.host,
            barrier_nm=g.barrier_nm, barrier_deep_nm=g.barrier_deep_nm, monolayer_factor=g.monolayer_factor,
            tunnel_ueV=g.tunnel_ueV, hop_width_meV=g.hop_width_meV, hop_ps=hop_ps, distance_nm=g.distance_nm,
            U_ee_meV=dot.U_ee_meV, U_eh_meV=dot.U_eh_meV, U_hh_meV=dot.U_hh_meV, U_hh_injector_meV=U_A,
            V_hh_meV=g.V_hh, attraction_meV=list(g.attraction), L1_meV=g.L1, L2_meV=g.L2,
            electron_gaps_meV=[dot.D_e_meV, dot.D_e2_meV], hole_gaps_meV=[dot.D_h_meV, dot.D_h2_meV],
            injector_gaps_meV=[g1, gap2], last_electron_room_meV=g.last_electron_room_meV,
            injector_electron_margin_meV=margin, phonon_factor=z,
            g_ueV=g_ueV, detuning_ueV=detuning, kappa_out_ueV=out, loss_ueV=loss, leak_ueV=leak, fermi_offset_meV=x_F,
            window_meV=res.window_meV, window_hole_meV=res.window_hole_meV, p_target=res.p_target, step_ps=res.step_ps,
            photons=res.photons, stored_photon=res.stored, hole_left=res.hole_left, in_injector=res.in_injector,
            left_after_removal=res.left_after_removal, loading=load.chance, loading_time_ps=load.time_ps,
            loading_edge_meV=load.edge_meV, lock_chance=lock, refill_chance=refill, p1=p1, p2=p2, g2=g2_sig,
            overlap=overlap, n_ph=n_ph, light_all=light, cycle_ps=cycle_ps, period_ns=period_ps * 1e-3,
            depletion_meV=depletion, removal_ps=removal, hold_ps=hold, open_rise_ps=rise, automatic=automatic)
        if real is not None:
            info["gate"] = dict(ratio=real.ratio, loading=real.loading, g2=real.g2, stored=real.stored,
                                stored_ideal=real.stored_ideal, step_ps=step_real, early=real.early,
                                jitter_factor=packet, release_overlap=release.overlap, late=max(release.late, 0.0),
                                next=nxt, six_open=release.six_open, hole_left=release.hole_left,
                                photon_left=release.photon_left)
            info["gate"]["light_loaded"] = release.light
            if donors > 0.0:
                info["gate"]["layer_electrons_cm2"] = gc.layer_electrons(donors, open_gain, g.distance_nm)
            if gate_donors > 0.0:
                info["gate"]["gate_layer_electrons_cm2"] = gc.gate_layer_electrons(gate_donors, open_gain, g.distance_nm)
            if donors > 0.0 or gate_donors > 0.0:
                info["gate"]["layer_rc_ps"] = gc.gate_time_ps(open_gain, g.distance_nm, donors, gate_donors)
            info.update(pair_mismatch_meV=align.mismatch_meV, pair_needed_field_kVcm=align.needed_field_kVcm,
                        pair_needed_sheet_cm2=align.needed_sheet_cm2)
        if calc is not None:
            info["calculated_line_nm"] = g.calculated_line_nm
            info["line_drift_meV_per_K"] = g.line_drift_meV_per_K
            info["sixth_to_seventh_meV" if dot.stored == 6 else "second_to_third_meV"] = res.window_meV
        if corr is not None:
            info.update(arm_leak_ueV=leak, arm_added_loss_ueV=r["arm_closed"].added_loss_ueV,
                        arm_open_width_ueV=out, arm_share_out=r["arm_open"].share, arm_early_share=corr.early,
                        arm_overlap_ratio=corr.overlap_ratio, arm_photon_ratio=corr.photon_ratio,
                        arm_opening_delay_ps=delay, arm_opening_rise_ps=rise)
        extra = {"beta": 1.0, "phonons_exact": True, "p_loaded": p1 + p2, "g2_signal": g2_sig,
                 "phonon_note": f"phonons: inside the solver they weaken the dot-cavity coupling (factor {z:.2f} on its "
                                "square) and shape the resonance of the hop; no separate HOM or efficiency factor is "
                                "applied",
                 "F_counted": F_counted, "onehole": turnstile_drive._json(info), "notes": notes}
        return SolverResult(g2_0=float(g2), n_ph=float(n_ph), I_single=float(overlap), inversion=None,
                            extra=extra, valid=not reasons, reasons=tuple(reasons))

    def eta_seconds(self, plan, n_points):
        return 2.0 * max(1, int(n_points))
