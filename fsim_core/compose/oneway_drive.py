"""Electrical one-way stored-photon drive ("electrical_one_way") of the composable engine: parameters, `resolve` and the
`oneway` solver. The physics is fsim_core/oneway_source.py (vertical dot pair, charge statistics, tunnelling, staircase
clock, cavity cycle with exact phonons); this module only wires the engine's emitter, cavity and rates into it.

The used hole is replaced through an always-on tunnel contact to the hole layer, after a fill time and a settling pause
that lengthen the cycle: in layer mode the contact works both ways (oneway_source.HoleContact, inside
hole_layer.layer_source) and one clock step is enough; in fixed mode it only replaces missing holes in the g2 count.
With one electron the second one leaves through the band edge of the emptied
reservoir well ("edge", a design on paper) or through an aligned drain level ("level", ideal case).

Two refill models: "layer" (default) computes the refill time and the stored photons from a thin hole layer next to the
dot (fsim_core/hole_layer.py), "fixed" takes the entered time. The injector holds two electrons, or one (the second
removed through a drain level, oneway_source.emptied_injector).

The reservoir well that fills the injector can refill it through its higher levels during the steps
(fsim_core/injector_reservoir.py); a third terminal that empties the well ("gated") or a smaller offset lowers that
chance, which is counted as a second photon.

With the hole layer and a real gate the release is modelled (fsim_core/line_release.py): the field of the open level
moves the lines of the optical dot, holes leave and arrive while the output opens, the exact run takes the line weight
into the coupling and runs at the field shift of the opening, the cavity sits on the strongest line of six holes, and the
gate cycle has a removal phase. open_ps and close_ps set the counting window and the closing of the output there. The
entered shift_meV is not used there. With the hole layer and a perfect gate only the photon number takes the line weight into the coupling.

Flow: the drive planner (drives.py) puts the raw parameters in plan.inputs["oneway"]; engine._prepare calls `resolve`,
which builds the DotPair, the clock, the cavity and the carrier distributions (plan.inputs["oneway_resolved"]);
`OneWaySolver` runs `run_source` (overlap, photons) and `count` (g2) on them.

[A] The closed cavity quality factor, the electrically opened output, the hole layer (or the entered refill time), the
drain level and the InP barrier masses are
assumptions; no such device has been made. Rates 1/ns, energies meV, times ps unless a name says otherwise.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import gate_clock as gc
from .. import hole_layer as hl
from .. import injector_reservoir as ir
from .. import line_release as lr
from .. import oneway_cavity as ow
from .. import oneway_source as osm
from .. import pair_alignment as pa
from .. import swept_cavity as sc
from .. import turnstile as ts
from ..lindblad import HBAR_MEV_NS
from . import materials, turnstile_drive
from .params import ParamSpec
from .registry import Solver
from .types import DrivePlan, SolverResult

MECHANISM = "one-way"
SUMMARY = ("One electron per clock cycle tunnels from an injector dot into a hole-filled dot. The photon goes into a "
           "closed cavity, the refilled hole shell blocks reabsorption, and a slow electrical opening releases it. Model "
           "calculation; no such device has been made.")

_ENERGY_NAMES = ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")
_HBAR_UEV_NS = HBAR_MEV_NS * 1000.0            # ueV ns: rates of the engine -> energies of the core
_HEIGHT_NM = 5.0                               # [A] dot height when the material has none
_TUNNEL_CAP = 0.35                             # [A] tunnel coupling at most this fraction of the total width
_WINDOW = 8.0                                  # [A] photons are counted 8 hbar / (kappa_out + loss) past the opening
_REFILL_RANGE = "15 to 160 ps"
_REFILL_REFS = ("Yan et al., arXiv:2212.10749; Loebl et al., arXiv:1911.11784; Suzuki et al., arXiv:1808.07527")
_ABS_DENSITY_CM2 = 1.3e17                      # [E] layer absorption: E_X n / this x patch area / mode area
_MODE_AREA_UM2 = 0.3                           # [E]
_FILL_LEVEL_MEV = 3.0                          # [A] first injector level above the well's band edge during the fill
_LEVER = 0.88                                  # [E] layer stack: share of offset_meV by which that level drops in the step
_WELL_MASS = 0.05                              # [A] electron mass of the reservoir well
_LAYER_OFFSET_NM = 2.0                         # half the layer width: centre distance = height / 2 + spacer + this
_PARAM_NAMES = ("drain", "edge_meV", "fill_ps", "layer_patch_nm", "set_ps", "refill_model", "layer_density_cm2",
                "layer_spacer_nm", "level_order", "lo_phonons", "injector", "residue", "Q_closed", "f_rep_MHz",
                "steps", "hold_ps", "barrier_nm", "injector_U_factor", "refill_ps", "hole_gap_factor", "extra_width_meV",
                "noise_cutoff_meV", "leak_ueV", "open_rise_ps", "shift_meV", "shift_ps", "hole_contact_ns", "mixture",
                "reservoir", "depletion_meV", "well_density_cm2", "offset_meV", "gate", "wait_ps", "gate_rc_ps",
                "fill_gain_meV", "wait_gain_meV", "fill_contact_ps", "escape_per_ns", "off_line_life_ns", "layer_sink",
                "tilt_loss",
                "open_gain_meV", "dipole_nm", "dipole_sign", "stark_quadratic", "removal_ps", "injector_diameter_nm",
                "jitter_ps", "open_ps", "close_ps", "pair_levels", "counter_field_kVcm", "barrier_sheet_cm2",
                "injector_depth_meV")
_GATE_DEFAULTS = {          # used only with gate = "real"
    "gate": ("ideal", "A", "the gate assumed by the one-way source model [A]"),
    "wait_ps": (0.0, "A", "clock found with the cycle calculation at 77 K [A]"),
    "gate_rc_ps": (7.5, "E", "gate time constant of a small patch, 6 to 9 ps [E]"),
    "fill_gain_meV": (94.0, "DR", "gate stack solved at a fill field of 2 kV/cm [DR]"),
    "wait_gain_meV": (-25.0, "A", "depth of the wait of the clock calculation [A]"),
    "fill_contact_ps": (7.0, "E", "tunnelling from the gate layer through the fill barrier [E]"),
    "escape_per_ns": (0.0, "DR", "the reservoir's own rates already take the carrier back [DR]"),
    "off_line_life_ns": (0.0, "A", "0 takes the dot's radiative lifetime [A]"),
    "layer_sink": (1.0, "DR", "hole layer and gate electrons as calculated [DR]"),
    "tilt_loss": (1.0, "DR", "tunnelling out through the emptied gate layer as calculated [DR]"),
    "jitter_ps": (0.0, "A", "0 takes the clock as perfect [A]"),
}
_DGAP_MEV = 33.6                               # [E] injector electron p above the dot's p, relative to the s levels
_STORE_CONTACT_PS = 10.0                       # [A] hole contact used for the thermal holes of B when the contact is off
_HOLE_GAP_KT = 5.0                             # [DR] below this hole s-p gap over k_B T the holes spread over many lines
_LINE_OFF_MEV = 3.0                            # [DR] a line moved this far by the open level: carriers in B do not emit
_EDGE_KT = 4.0                                 # [DR] the injector's last electron must lie this far below the layer edge
_PAIR_NOTE_MEV = 5.0                           # [A] a calculated gap of the levels above this is named in a note


# ------------------------------------------------------------------ parameters
def _P(name, unit, default, tex, help, *, lo=None, hi=None, scale="lin", choices=None, visible_if=None):
    return ParamSpec(name, unit, default, lo=lo, hi=hi, scale=scale, tag="A", source="one-way source model default [A]",
                     help=help, tex=tex, choices=choices, sweepable=choices is None, visible_if=visible_if)


def params() -> list:
    """ParamSpecs of the one-way source (the detector inputs irf_ps and bg_frac are added by drives.py)."""
    layer = {"refill_model": ["layer"]}
    patch = ("Calculated: no measurement of refill by a hole layer next to a dot with five holes is known; the layer must "
             "be a patch of about 100 nm.")
    return [
        _P("refill_model", "", "layer", r"\mathrm{refill}",
           "Refill time and photons computed from a thin hole layer next to the dot (layer), or the time entered in "
           "refill_ps (fixed).", choices=("layer", "fixed")),
        _P("layer_density_cm2", "cm^-2", 3e12, r"n_{\mathrm{lay}}", f"Hole density of the layer. {patch}", lo=1e11,
           hi=1e13, scale="log", visible_if=layer),
        _P("layer_spacer_nm", "nm", 1.6, r"d_{\mathrm{sp}}",
           "InP between the dot and the layer; centre distance = height / 2 + spacer + 2 nm. At 1.6 nm the layer is also "
           f"the hole contact (about 10 ps); 4 nm of InP would need 0.04 to 0.45 us. {patch}", lo=1.5, hi=12.0,
           visible_if=layer),
        _P("layer_patch_nm", "nm", 50.0, r"r_{\mathrm{lay}}",
           "Radius of the hole-layer patch; its holes absorb light.", lo=20.0, hi=200.0, visible_if=layer),
        _P("level_order", "", "intermediate", r"\mathrm{levels}",
           f"Order of the hole d and 2s levels, unmeasured. {patch}", choices=tuple(hl.LEVEL_ORDERS), visible_if=layer),
        _P("lo_phonons", "", "on", r"\mathrm{LO}", "Optical (LO) phonons in the electron hop.", choices=("on", "off")),
        _P("injector", "", "two", r"N_{\mathrm{inj}}",
           "Electrons in the injector at the start: the filled shell in equilibrium (two), or one, the second removed "
           "through a drain. Above 150 K an optical phonon lets a second electron into the dot; with one electron "
           "there is no second one. The second electron leaves through the emptied reservoir well (three terminals); a "
           "design on paper.", choices=("two", "one")),
        _P("drain", "", "edge", r"\mathrm{drain}",
           "How the second electron leaves: the band edge of the emptied reservoir well (edge), or a drain level aligned "
           "with it (level: ideal case, needs one more aligned dot layer).", choices=("edge", "level"),
           visible_if={"injector": ["one"]}),
        _P("edge_meV", "meV", 18.0, r"E_{\mathrm{edge}}", "Height of the well's band edge above the first electron.",
           lo=2.0, hi=30.0, visible_if={"injector": ["one"], "drain": ["edge"]}),
        _P("residue", "1", 3e-3, r"p_{\mathrm{res}}", "Chance that the second electron was not removed.", lo=1e-6,
           hi=0.1, scale="log", visible_if={"injector": ["one"]}),
        _P("reservoir", "", "gated", r"\mathrm{res}",
           "What the reservoir well does during the step: a third terminal empties it after the fill (gated: three "
           "terminals), or it stays full (one_voltage: two terminals) and can refill the injector through its p, d and f "
           "levels.", choices=("gated", "one_voltage"), visible_if={"injector": ["two"]}),
        _P("depletion_meV", "meV", 200.0, r"E_{\mathrm{dep}}",
           "Gated: Fermi level this far below the band edge of the well during the step. About 40 meV is enough at 77 K, "
           "60 to 80 at 150 K, 110 to 130 at 230 K, 160 to 200 at 300 K.", lo=0.0, hi=400.0),
        _P("well_density_cm2", "cm^-2", 1.2e12, r"n_{\mathrm{well}}", "Electron density of the filled reservoir well.",
           lo=1e11, hi=5e12, scale="log"),
        _P("offset_meV", "meV", 165.0, r"\Delta_{\mathrm{off}}",
           "How far the injector waits below resonance during the fill. With two terminals the smallest refill is found "
           "near 80 to 100 meV in narrow dots.", lo=40.0, hi=250.0),
        _P("Q_closed", "1", 8e5, r"Q_{\mathrm{cl}}",
           r"Quality factor $Q_{\mathrm{cl}}$ of the cavity with the output closed; the TOTAL internal loss is "
           r"$E_X/Q_{\mathrm{cl}}$, including the absorption of the hole layer.", lo=1e4, hi=1e8, scale="log"),
        _P("f_rep_MHz", "MHz", 1000.0, r"f_{\mathrm{rep}}",
           "Clock rate. The cycle (steps, delay, opening, counting window) must fit into the period.", lo=1.0, hi=5000.0,
           scale="log"),
        _P("steps", "", "1", r"N_{\mathrm{step}}",
           "Number of steps of the injector level. With the hole contact on, one step is enough, because the electron hops "
           "only while the dot holds six holes. Without it, three steps serve five, six and seven holes.",
           choices=("1", "3", "5")),
        _P("hold_ps", "ps", 60.0, r"t_{\mathrm{hold}}", "Length of each step.", lo=5.0, hi=500.0),
        _P("barrier_nm", "nm", 8.0, r"d_{\mathrm b}",
           "InP barrier between the injector dot and the optical dot.", lo=3.0, hi=12.0),
        _P("injector_U_factor", "1", 1.1, r"f_{U_{\mathrm A}}",
           "Charging energy of the injector dot relative to the optical dot; above 1 means a smaller injector dot. A "
           "seventh hole in the optical dot nearly cancels the lock that keeps a second electron out; about 1.1 "
           "restores it at 150 K. 1 = two equal dots.", lo=0.8, hi=1.5),
        _P("refill_ps", "ps", 20.0, r"\tau_{\mathrm{ref}}",
           "Refill time of the hole s shell after the photon is emitted. ASSUMED: no measurement for a dot with five "
           f"holes is known; one or two carriers in related dots take {_REFILL_RANGE} ({_REFILL_REFS}).", lo=0.2,
           hi=2000.0, scale="log", visible_if={"refill_model": ["fixed"]}),
        _P("hole_gap_factor", "1", 0.5, r"f_{\Delta_h}",
           "Factor on the level solver's hole s-p gap (the solver uses a light hole mass).", lo=0.1, hi=1.0),
        _P("extra_width_meV", "meV", 0.6, r"w_{\mathrm{inj}}",
           "Extra full width of the tunnelling resonance.", lo=0.05, hi=5.0),
        _P("noise_cutoff_meV", "meV", 5.0, r"E_{\mathrm c}", "Bandwidth of the dephasing noise.", lo=1.0, hi=20.0),
        _P("leak_ueV", "ueV", 0.2, r"\hbar\kappa_{\mathrm{cl}}", "Output leak while the cavity is closed.", lo=0.0,
           hi=50.0),
        _P("open_rise_ps", "ps", 50.0, r"t_{\mathrm{open}}", "Opening time of the output.", lo=0.0, hi=1000.0),
        _P("shift_meV", "meV", 10.0, r"\Delta_{\mathrm{sh}}",
           "Line shift away from the cavity before the opening. Not used with the hole layer and a real gate: there the "
           "field of open_gain_meV moves the lines.", lo=0.0, hi=50.0),
        _P("open_gain_meV", "meV", -75.0, r"E_{\mathrm{open}}",
           "Energy an electron would gain by hopping from the injector to the dot while the output is open; its field "
           "moves the lines of the dot and changes the hole number.", lo=-200.0, hi=200.0,
           visible_if={"gate": ["real"]}),
        ParamSpec("dipole_nm", "nm", 0.4, lo=0.1, hi=0.5, scale="lin", tag="E",
                  source="0.4 nm, InAs/GaAs (Fry et al. 2000) [E]; 0.14 nm, InAs/InP (Aghaeimeibodi et al. 2019) [E]",
                  help="Dipole length of the line of the dot along the field.", tex=r"d_{z}", sweepable=True,
                  visible_if={"gate": ["real"]}),
        _P("dipole_sign", "", "-1", r"s_{d}",
           "Direction of the field shift: -1 = the field at the opening lowers the line. Not known for this dot.",
           choices=("-1", "+1"), visible_if={"gate": ["real"]}),
        _P("stark_quadratic", "ueV/(kV/cm)^2", 0.0, r"\beta",
           "Quadratic term of the field shift, always downward; 0.19 was measured for InAs/InP dots [E].", lo=0.0,
           hi=1.0, visible_if={"gate": ["real"]}),
        _P("removal_ps", "ps", 120.0, r"t_{\mathrm{rem}}",
           "After the opening the level returns to the step with the output closed, so an electron left in the dot "
           "emits into the closed cavity; that light is not counted. Adds to the cycle.", lo=0.0, hi=2000.0,
           visible_if={"gate": ["real"]}),
        _P("open_ps", "ps", 0.0, r"t_{\mathrm{win}}",
           "Time from the start of the opening until the output starts to close; photons and overlap are counted in this "
           "window. 0 = automatic (the model's own counting window); otherwise at least open_rise_ps + 1. Used with the "
           "hole layer and a real gate.", lo=0.0, hi=2000.0, visible_if={"gate": ["real"]}),
        _P("close_ps", "ps", 0.0, r"t_{\mathrm{close}}",
           "Time after the counting window in which the output closes while the gate stays at the open level, before the "
           "removal. It lengthens the open phase of the gate cycle and the clock period. With open_ps above 0 the output "
           "width falls linearly to the leak in this time and the light of the closing is counted; with open_ps = 0 it "
           "is not [A]. Used with the hole layer and a real gate.", lo=0.0, hi=2000.0,
           visible_if={"gate": ["real"]}),
        _P("injector_diameter_nm", "nm", 0.0, r"D_{\mathrm A}",
           "Width of the injector dot in the gate cycle; 0 = as wide as the optical dot.", lo=0.0, hi=60.0,
           visible_if={"gate": ["real"]}),
        _P("shift_ps", "ps", 20.0, r"t_{\mathrm{sh}}", "Duration of the line shift.", lo=0.0, hi=500.0),
        _P("hole_contact_ns", "ns", 0.01, r"\tau_{\mathrm h}",
           "Time in which the always-on tunnel contact to the hole layer moves one hole (in layer mode both ways; in "
           "fixed mode it only replaces a missing hole in the g2 count); 0 = no contact, then nothing replaces the used "
           "hole.", lo=0.0, hi=1000.0),
        _P("fill_ps", "ps", 200.0, r"t_{\mathrm{fill}}",
           "Time before the steps in which the reservoir fills the injector (99 % after about 180 ps with a tunnelling "
           "time of 40 ps). With a perfect gate it counts in the cycle length only; with a real gate it is the fill "
           "of the gate cycle (about 1400 ps at 77 K).", lo=20.0, hi=2000.0),
        _P("set_ps", "ps", 100.0, r"t_{\mathrm{set}}",
           "Pause before the steps in which the hole number settles; counts in the cycle length only.", lo=0.0,
           hi=1000.0),
        _P("mixture", "", "quick", r"\mathrm{mixture}",
           "Overlap from the most likely charge numbers (quick) or from the full mixture of starts (exact).",
           choices=("quick", "exact")),
        _P("pair_levels", "", "assumed", r"\mathrm{align}",
           "Whether the electron levels of the two dots line up at the step: taken for granted (assumed), or the gap that "
           "a simple balance of the charges and the field gives is used in the gate cycle (calculated).",
           choices=("assumed", "calculated"), visible_if={"gate": ["real"]}),
        ParamSpec("counter_field_kVcm", "kV/cm", 18.0, lo=0.0, hi=250.0, scale="lin", tag="DR",
                  source="field of the solved gate stack at the step [DR]",
                  help="Field at the dots during the step that pulls the electron back to the injector.",
                  tex=r"F_{\mathrm{c}}", sweepable=True, visible_if={"gate": ["real"]}),
        _P("barrier_sheet_cm2", "cm^-2", 0.0, r"N_{\mathrm s}",
           "Ionised dopants in the thin barrier between the injector and the layer that fills it; their field adds to "
           "the counter field.", lo=0.0, hi=2e12, visible_if={"gate": ["real"]}),
        _P("injector_depth_meV", "meV", 0.0, r"E_{\mathrm{dA}}",
           "How much deeper the injector binds its electron than the dot; 0 for two equal dots.", lo=-50.0, hi=200.0,
           visible_if={"gate": ["real"]}),
    ] + gc.params(_GATE_DEFAULTS)


def plan_inputs(g) -> dict:
    """Raw one-way parameters read through the drive's getter `g`."""
    return {n: g(n) for n in _PARAM_NAMES}


# ------------------------------------------------------------------ resolve
def _refuse(msg):
    """A clean refusal: SolverUnavailable is a ValueError, so callers that expect either get it."""
    from .solvers import SolverUnavailable          # solvers imports this module
    raise SolverUnavailable(f"one-way source: {msg}")


def _energies(em, material_kind):
    if em.solved is not None:
        if not em.solved.energies:
            _refuse(em.solved.error or "the level solver gives no energies for this dot")
        return dict(em.solved.energies), ""
    dot = turnstile_drive._PRESETS.get(material_kind)
    if dot is None:
        _refuse(f"no charging energies are on file for material {material_kind!r} (only a level-solved material or "
                f"{sorted(turnstile_drive._PRESETS)})")
    note = f"one-way: energies of the {dot.name} preset (turnstile values); the InP barrier masses are kept [A]"
    return {n: getattr(dot, n) for n in _ENERGY_NAMES}, note


def pair_of(em, rt, p, material_kind, height_nm=None):
    """(DotPair with the tunnel coupling used, pair's own coupling, height_nm, total width meV, notes). Needs no cavity."""
    energies, note = _energies(em, material_kind)
    notes = [note] if note else []
    if height_nm is None:
        height_nm = _HEIGHT_NM
        notes.append(f"one-way: the material has no dot height; {_HEIGHT_NM:g} nm is assumed [A]")
    try:
        pair = osm.dot_pair(energies, float(height_nm), barrier_nm=float(p["barrier_nm"]),
                            hole_gap_factor=float(p["hole_gap_factor"]),
                            injector_U_factor=float(p["injector_U_factor"]))
    except ValueError as exc:
        _refuse(f"the dot pair cannot be built: {exc}")
    own = pair.tunnel_meV
    width = HBAR_MEV_NS * float(rt.gamma_star_ns) + float(p["extra_width_meV"])
    if own > _TUNNEL_CAP * width:
        pair = replace(pair, tunnel_meV=_TUNNEL_CAP * width)
        notes.append(f"one-way: tunnel coupling capped at {_TUNNEL_CAP:g} x total width = {pair.tunnel_meV:.3g} meV "
                     f"(the pair gives {own:.3g} meV; the rate picture needs a coupling below the width)")
    return pair, own, float(height_nm), width, notes


def screened(bare, p, T_K, height_nm, U_hh_meV):
    """(pair screened by the hole layer, the layer, density felt under the dot in cm^-2)."""
    barrier = float(p["barrier_nm"])
    layer = hl.HoleLayer(float(p["layer_density_cm2"]),
                         distance_nm=0.5 * height_nm + float(p["layer_spacer_nm"]) + _LAYER_OFFSET_NM)
    states = hl.hole_states(float(U_hh_meV), bare.hole_gap_meV, height_nm, *hl.LEVEL_ORDERS[p["level_order"]])
    felt = hl.density_under_dot(layer, T_K, injector_distance_nm=height_nm + barrier, dot_height_nm=height_nm,
                                transition_length_nm=states.length_nm)[2]
    pair = hl.screened_pair(bare, replace(layer, density_cm2=felt), T_K, height_nm, barrier)
    return pair, layer, felt


def resolve(plan: DrivePlan, em, rt, T_K: float, material_kind: str, height_nm=None, diameter_nm=None,
            gamma_T_model=None, injector_dot=None) -> DrivePlan:
    """Fill a one-way plan with the dot pair, clock, cavity and carrier distributions; identity for any other plan.
    injector_dot(diameter_nm) builds the material's emitter at another width, for injector_diameter_nm.
    Raises SolverUnavailable (a ValueError) where the model has no number."""
    p = plan.inputs.get("oneway")
    if p is None or "oneway_resolved" in plan.inputs:
        return plan
    T = float(T_K)
    if not (rt.kappa_ns is not None and rt.kappa_ns > 0.0 and float(rt.g_ns) > 0.0):
        _refuse("the structure has no cavity mode; choose a structure with a coupling g and a width kappa")
    if abs(float(rt.detuning_ueV)) > 50.0:
        _refuse(f"the structure's cavity detuning is {float(rt.detuning_ueV):.4g} ueV; the model parks the dot on the "
                "cavity resonance, so set the structure detuning below 50 ueV")
    g_ueV = _HBAR_UEV_NS * float(rt.g_ns)
    width_open = _HBAR_UEV_NS * float(rt.kappa_ns)
    Q = float(p["Q_closed"])
    loss = 1000.0 * float(em.E_X_meV) / Q                        # ueV
    out = width_open - loss
    if not out > 0.0:
        _refuse(f"the output is not positive: the open cavity width {width_open:.4g} ueV is not above the closed-cavity "
                f"loss E_X / Q_closed = {loss:.4g} ueV; raise drive.Q_closed or widen the cavity")

    bare, own, height, width, notes = pair_of(em, rt, p, material_kind, height_nm)
    energies, _ = _energies(em, material_kind)
    pair, layer, felt = bare, None, None
    if p["refill_model"] == "layer":
        try:
            pair, layer, felt = screened(bare, p, T, height, energies["U_hh"])
        except ValueError as exc:
            _refuse(f"the hole layer cannot be computed: {exc}")
    if not pair.lock_meV > 0.0:
        _refuse(f"lock = {pair.lock_meV:.3g} meV is not positive: the used hole does not move the electron level")
    steps = int(p["steps"])
    electrons = 1 if p["injector"] == "one" else 2
    clock = osm.Clock(osm.staircase(pair, steps, electrons), hold_ps=float(p["hold_ps"]), shift_meV=float(p["shift_meV"]),
                      shift_ps=float(p["shift_ps"]), open_rise_ps=float(p["open_rise_ps"]))
    tail = min(_WINDOW * sc.HBAR / (out + loss), 1500.0)
    window, closing = 0.0, 0.0
    if p["gate"] == "real" and layer is not None:      # the release: a chosen counting window and the closing after it
        window, closing = float(p["open_ps"]), float(p["close_ps"])
        if window > 0.0:
            if window < clock.open_rise_ps + 1.0:
                _refuse(f"open_ps ({window:g} ps) is the time from the start of the opening until the output starts to "
                        f"close, so it must be at least open_rise_ps + 1 ({clock.open_rise_ps + 1.0:g} ps); 0 is "
                        "automatic")
            tail = window - clock.open_rise_ps
    t_steps = steps * clock.hold_ps
    fill, settle = float(p["fill_ps"]), float(p["set_ps"])
    opened = t_steps + clock.open_delay_ps + clock.open_rise_ps
    # a chosen counting window ends on time, also with a shift that lasts longer
    cycle_ps = fill + settle + (opened if window > 0.0 else max(t_steps + clock.shift_ps, opened)) + tail
    pause_ps = settle
    if p["gate"] == "real":                 # the real gate has its own pause and a voltage edge on the steps
        pause_ps = float(p["wait_ps"])
        cycle_ps += pause_ps - settle + gc.EDGE_RC * float(p["gate_rc_ps"])
        if layer is not None:
            cycle_ps += float(p["removal_ps"]) + closing
    injector = None
    width_A = float(p["injector_diameter_nm"])
    if p["gate"] == "real" and layer is not None and width_A > 0.0:
        if injector_dot is None or em.solved is None:
            _refuse("injector_diameter_nm needs a dot with calculated levels")
        try:
            em_A = injector_dot(width_A)
        except ValueError as exc:
            _refuse(f"the injector dot cannot be built: {exc}")
        bare_A, _, _, _, more = pair_of(em_A, rt, p, material_kind, height_nm)
        energies_A, _ = _energies(em_A, material_kind)
        try:
            injector = (screened(bare_A, p, T, height, energies_A["U_hh"])[0], energies_A["B_e"])
        except ValueError as exc:
            _refuse(f"the injector dot cannot be computed: {exc}")
        notes += [f"one-way: injector dot: {m.split(': ', 1)[-1]}" for m in more]
    period_ps = 1e6 / float(plan.f_rep_MHz)
    if cycle_ps > period_ps:
        _refuse(f"the clock cycle ({cycle_ps:.4g} ps: fill {fill:g} ps, pause {pause_ps:g} ps, steps, delay, opening and "
                f"counting window{f', closing {closing:g} ps' if closing else ''}) is longer than the period ({period_ps:.4g} ps) at f_rep_MHz = {plan.f_rep_MHz:g}")
    cavity = ow.Cycle(g_ueV=g_ueV, kappa_out_ueV=out, kappa_int_ueV=loss, kappa_closed_ueV=float(p["leak_ueV"]),
                      tail_ps=tail)
    p_h = osm.shell_numbers(bare.U_hh_meV, bare.hole_gap_meV, T, 6)     # charge numbers from the unscreened pair

    # [DR] thermionic escape of the sixth hole, attempt rate as in turnstile.py
    room = energies["B_h"] - 5.0 * bare.U_hh_meV - bare.hole_gap_meV
    dwell_ns = math.exp(min(room / (ts.KB_MEV_K * T), 690.0)) / 1000.0
    # [DR] thermionic escape of the waiting electron over the barrier, same attempt rate
    dwell_e_ns = math.exp(min(energies["B_e"] / (ts.KB_MEV_K * T), 690.0)) / 1000.0
    absorption = None
    if layer is not None:                                        # [E] free-hole absorption of the patch, in ueV
        area = math.pi * (float(p["layer_patch_nm"]) * 1e-3) ** 2
        absorption = 1000.0 * float(em.E_X_meV) * layer.density_cm2 / _ABS_DENSITY_CM2 * area / _MODE_AREA_UM2
    resolved = {"absorption_ueV": absorption, "pair": pair, "bare": bare, "layer": layer, "felt_cm2": felt,
                "energies": energies,
                "diameter_nm": None if diameter_nm is None else float(diameter_nm), "electrons": electrons,
                "electron_dwell_ns": dwell_e_ns, "tunnel_pair_meV": own, "clock": clock, "cavity": cavity,
                "p_holes": p_h, "width_total_meV": width, "height_nm": height, "steps": steps, "cycle_ps": cycle_ps,
                "period_ns": period_ps * 1e-3, "hole_dwell_ns": dwell_ns, "hole_room_meV": room,
                "material_kind": material_kind, "notes": notes, "gamma_T_model": gamma_T_model, "injector": injector,
                "close_followed_ps": closing if window > 0.0 else 0.0,     # the closing that the release follows
                "fixed_window": window > 0.0,
                "linewidth_ueV": _HBAR_UEV_NS * float(rt.gamma_star_ns)}
    return replace(plan, inputs={**plan.inputs, "oneway_resolved": resolved})


# ------------------------------------------------------------------ the real gate
def _gate_cycle(r, p, em, T, line_weight, rest_fermi, step_ps, open_ps, release=None, step_gain=0.0):
    """gate_clock.run for this device: hop line with the hole layer and the gate electrons, thermal holes of B.
    rest_fermi = Fermi level of the reservoir outside the fill; the injector level follows the gate.
    release (hole layer only) = dict(states, hold_ps, stored_hold): the open level, the lines of B, the removal phase
    and the feed calibrated on the exact run."""
    pair, bare, cavity = r["pair"], r["bare"], r["cavity"]
    height, barrier = r["height_nm"], float(p["barrier_nm"])
    d = height + barrier
    layer = r["layer"]
    centre = 0.5 * height + float(p["layer_spacer_nm"]) + _LAYER_OFFSET_NM if layer is None else layer.distance_nm
    electrons = gc.layer(gc.GATE_ELECTRONS, 12.5)
    layers = ((electrons, gc.GATE_ELECTRONS_NM, gc.GATE_ELECTRONS_NM + d),)
    if layer is not None:
        layers = ((replace(layer, density_cm2=r["felt_cm2"]), centre + d, centre),) + layers
    cloud = osm.lateral_width_nm(bare.U_ee_meV, height)
    sink = gc.sink_density(cloud, height, layers, T, float(p["layer_sink"]))
    modes = None
    if p["lo_phonons"] == "on":
        modes = osm.lo_modes(cloud, height, r["diameter_nm"] or 2.65 * cloud, barrier)
    cutoff = float(p["noise_cutoff_meV"])
    line = osm.hop_rates(em.phonon, T, r["linewidth_ueV"], float(p["extra_width_meV"]), cutoff, extra_density=sink,
                         lo_modes=modes)
    B_e = r["energies"]["B_e"]
    try:                                    # p level of the injector: higher, so its barrier is lower
        lower = (osm.tunnel_coupling_meV(height, barrier, B_e - pair.inj_gap_meV)
                 / osm.tunnel_coupling_meV(height, barrier, B_e))
    except ValueError:
        lower = 2.0
    contact_ps = float(p["hole_contact_ns"]) * 1000.0 or _STORE_CONTACT_PS
    density, mass = gc.GATE_ELECTRONS[:2]
    dots = gc.Dots(
        carriers=r["electrons"], U_A_meV=pair.U_inj_meV, gap_A_meV=pair.inj_gap_meV, gap_B_meV=pair.inj_gap_meV,
        dgap_meV=_DGAP_MEV, U_BB_meV=pair.U_ee_meV, V_AB_meV=pair.V_ee_meV, tunnel_meV=pair.tunnel_meV,
        tunnel_p_meV=pair.tunnel_meV * lower, line=line,
        optical=osm.hop_rates(em.phonon, T, r["linewidth_ueV"], 0.1, cutoff, phonon_factor=1.0),
        g_ueV=cavity.g_ueV, line_weight=line_weight, loss_ueV=cavity.kappa_int_ueV, distance_nm=d,
        stored=gc.hole_store(pair, T, contact_ps, centre / d),
        leak_ueV=cavity.kappa_closed_ueV, out_ueV=cavity.kappa_out_ueV,
        contact=gc.Contact(fill_fermi_meV=ir.fermi_level_meV(density, mass, T), rest_fermi_meV=rest_fermi,
                           lever=(gc.GATE_ELECTRONS_NM - 0.5 * gc.GATE_ELECTRONS[2]) / d,
                           offset_meV=gc.GATE_CONFINEMENT_MEV),
        lifetime_ns=1.0 / (em.gamma0_ns + em.k_nr_ns))
    gate = gc.Gate(fill_ps=float(p["fill_ps"]), wait_ps=float(p["wait_ps"]), rc_ps=float(p["gate_rc_ps"]),
                   fill_gain_meV=float(p["fill_gain_meV"]), wait_gain_meV=float(p["wait_gain_meV"]),
                   fill_contact_ps=float(p["fill_contact_ps"]), escape_per_ns=float(p["escape_per_ns"]),
                   off_line_life_ns=float(p["off_line_life_ns"]), tilt_loss=float(p["tilt_loss"]))
    if release is None:
        return gc.run(dots, gate, T, step_ps, open_ps, step_gain=step_gain)
    if r["injector"] is not None:                       # A of another width; the hop into B keeps B's gap
        pair_A, B_e_A = r["injector"]
        try:
            lower_A = (osm.tunnel_coupling_meV(height, barrier, B_e_A - pair_A.inj_gap_meV)
                       / osm.tunnel_coupling_meV(height, barrier, B_e_A))
        except ValueError:
            lower_A = 2.0
        dots = replace(dots, U_A_meV=pair_A.U_inj_meV, gap_A_meV=pair_A.inj_gap_meV,
                       tunnel_p_meV=pair_A.tunnel_meV * lower_A,
                       dgap_meV=dots.dgap_meV + pair_A.inj_gap_meV - dots.gap_A_meV)
    line_of = lr.gate_line(release["states"], pair, contact_ps, centre / d, T, d, float(p["dipole_nm"]),
                           float(p["dipole_sign"]), float(p["stark_quadratic"]))
    dots, _, release["feed_missed"] = gc.calibrate_feed(dots, gate, T, release["hold_ps"], release["stored_hold"],
                                                        line=line_of)
    real = gc.run(dots, gate, T, step_ps, open_ps, open_gain=float(p["open_gain_meV"]), line=line_of,
                  removal_ps=float(p["removal_ps"]), step_gain=step_gain,
                  # carriers left in B count as second photons unless the open level has moved their line well off
                  photons_only=abs(lr.field_shift_meV(float(p["open_gain_meV"]), d, float(p["dipole_nm"]),
                                                      float(p["dipole_sign"]),
                                                      float(p["stark_quadratic"]))) >= _LINE_OFF_MEV)
    # the injector's last electron at the step against the edge of the gate layer
    contact = dots.contact
    first = gc.fill_first_meV(T, contact.fill_fermi_meV, dots.U_A_meV, dots.gap_A_meV, gate.fill_contact_ps,
                              contact.mass_ratio, dots.carriers)
    release["last_electron_meV"] = (first + contact.offset_meV + contact.lever * gate.fill_gain_meV
                                    + (dots.carriers - 1) * dots.U_A_meV)
    return real


# ------------------------------------------------------------------ solver
class OneWaySolver(Solver):
    name = "oneway"
    label = "One-way stored-photon cycle"
    summary = ("Clock cycle of the one-way source: tunnelling from the injector dot, hole-shell refill, closed cavity, "
               "line shift and opening, with exact phonons; g2 from a counting master equation.")

    def supports(self, plan, em, rt):
        if "oneway_resolved" not in plan.inputs:
            return False, "only resolved one-way plans (drive electrical_one_way)"
        return True, ""

    def run(self, plan, em, rt):
        r = plan.inputs["oneway_resolved"]
        p = plan.inputs["oneway"]
        pair, bare, clock, cavity = r["pair"], r["bare"], r["clock"], r["cavity"]
        T = float(plan.inputs["T_K"])
        cutoff = float(p["noise_cutoff_meV"])
        extra_width = float(p["extra_width_meV"])
        height, barrier = r["height_nm"], float(p["barrier_nm"])
        layered = r["layer"] is not None
        lo = p["lo_phonons"] == "on"
        # the photon's dephasing follows the rates passed in (setup.hom_fast_fraction); the tunnelling keeps the resolved width
        width_ueV = _HBAR_UEV_NS * float(rt.gamma_star_ns)
        src, ratio, modes = None, None, None
        released = layered and p["gate"] == "real"
        closing = r["close_followed_ps"] if released else 0.0
        fixed_window = released and r["fixed_window"]
        open_gain = float(p["open_gain_meV"])
        contact_ps = float(p["hole_contact_ns"]) * 1000.0
        contact = osm.HoleContact(tau_ps=contact_ps) if layered and contact_ps > 0.0 else None      # two-way contact
        p_h, p_start = r["p_holes"], r["p_holes"]
        try:
            if lo:
                length = osm.lateral_width_nm(bare.U_ee_meV, height)
                modes = osm.lo_modes(length, height, r["diameter_nm"] or 2.65 * length, barrier)
            noise = (hl.hop_noise(bare, replace(r["layer"], density_cm2=r["felt_cm2"]), T, height, barrier)
                     if layered else None)
            rates = osm.hop_rates(em.phonon, T, r["linewidth_ueV"], extra_width, cutoff, extra_density=noise,
                                  lo_modes=modes)
            if r["electrons"] == 1:                     # drain hop: same line shape, no noise of the layer
                drain = osm.hop_rates(em.phonon, T, r["linewidth_ueV"], extra_width, cutoff, lo_modes=modes)
                edge = float(p["edge_meV"]) if p["drain"] == "edge" else None
                p_e, ratio = osm.emptied_injector(bare, drain, float(p["residue"]), edge_meV=edge)
            else:
                p_e = osm.shell_numbers(bare.U_inj_meV, bare.inj_gap_meV, T, 2)
            # refill of the injector from its reservoir well during the steps
            one_e = r["electrons"] == 1
            gated = one_e or p["reservoir"] == "gated"
            first = (-float(p["edge_meV"]) if one_e and p["drain"] == "edge"
                     else _FILL_LEVEL_MEV - _LEVER * float(p["offset_meV"]))
            fermi = (-float(p["depletion_meV"]) if gated
                     else ir.fermi_level_meV(float(p["well_density_cm2"]), _WELL_MASS, T))
            well = ir.Reservoir(fermi, fill_level_meV=_FILL_LEVEL_MEV + bare.U_inj_meV)
            levels = ir.places(first, bare.U_inj_meV, bare.inj_gap_meV, electrons_left=0 if one_e else 1)
            res_rates = ir.refill_rates(well, levels, bare.inj_gap_meV, T)
            r_in = ir.refill_chance(res_rates, r["steps"] * clock.hold_ps)
            refill = float(p["refill_ps"])
            if layered:
                src = hl.layer_source(
                    em.phonon, T, r["linewidth_ueV"], r["energies"], height, clock, r["layer"],
                    level_order=p["level_order"], hole_gap_factor=float(p["hole_gap_factor"]), barrier_nm=barrier,
                    tunnel_meV=bare.tunnel_meV, g_ueV=cavity.g_ueV, kappa_int_ueV=cavity.kappa_int_ueV,
                    leak_ueV=cavity.kappa_closed_ueV, diameter_nm=r["diameter_nm"], lo=lo,
                    extra_width_meV=extra_width, cutoff_meV=cutoff, p_electrons=p_e, hole_contact=contact,
                    injector_U_factor=float(p["injector_U_factor"]), strongest_only=released)
                refill = float(src.refill_ps)
                if not (math.isfinite(refill) and refill > 0.0):
                    _refuse(f"the hole layer gives no finite refill time ({refill!r} ps)")
            if contact is not None:
                p_h = osm.contact_holes(pair, contact, T, r["electrons"])
                p_start = [0.0] * 6 + [1.0]                     # the overlap is that of six holes
            bath = sc.bath(em.phonon, T, dt_ps=0.2, memory_ps=12, width_ueV=width_ueV, cutoff_meV=cutoff)
            exact_clock, exact_cavity = clock, cavity
            if layered:                                 # the line weight acts in the coupling; B with six holes
                weight = src.line_weight_eff
                exact_cavity = replace(cavity, g_ueV=cavity.g_ueV * math.sqrt(weight))
                p_six = [0.0] * 6 + [1.0]
            if released:                                # the true shift of the opening; model corrections below
                d = height + barrier
                shift_open = lr.field_shift_meV(open_gain, d, float(p["dipole_nm"]), float(p["dipole_sign"]),
                                                float(p["stark_quadratic"]))
                exact_clock = replace(clock, shift_meV=shift_open, off_meV=open_gain)
            res = osm.run_source(bath, pair, rates, exact_clock, exact_cavity if released else cavity, refill,
                                 p_electrons=p_e, p_holes=p_six if released else p_start,
                                 exact_mixture=p["mixture"] == "exact", close_ps=closing,
                                 fixed_window=fixed_window)
            photons_exact = float(res.photons)
            if layered and not released:
                photons_exact = float(osm.run_source(bath, pair, rates, clock, exact_cavity, refill, p_electrons=p_e,
                                                     p_holes=p_six, want_overlap=False).photons)
            photons_release, overlap = photons_exact, float(res.overlap)
            if released:
                states = hl.hole_states(float(r["energies"]["U_hh"]), pair.hole_gap_meV, float(height),
                                        *hl.LEVEL_ORDERS[p["level_order"]], eps_r=r["layer"].eps_r)
                photons_release, overlap = lr.release(
                    photons_exact, overlap, states=states, rates=rates, pair=pair, cavity=cavity,
                    B=lr.phonon_factor(em.phonon, T), refill_ps=refill, width_ueV=width_ueV, clock=exact_clock,
                    t_on_ps=r["steps"] * clock.hold_ps, line_weight=weight, level_meV=open_gain,
                    shift_meV=shift_open, contact_tau_ps=None if contact is None else contact.tau_ps,
                    lever=r["layer"].distance_nm / d, open_ps=float(p["open_ps"]), close_ps=closing)
            if contact is not None:                             # the electron count of layer_source
                cnt = osm.Counting(p0=1.0 - src.p1 - src.p2, p1=src.p1, p2=src.p2, g2=src.g2,
                                   mean_photon_time_ps=float("nan"))
            else:
                cnt = osm.count(pair, rates, clock, p_e, p_h, hole_contact_ps=contact_ps or None)
        except ValueError as exc:
            if str(exc).startswith("one-way source:"):
                raise
            _refuse(str(exc))

        # layer mode: photons of all thermal hole states instead of the single one of run_source; the waiting electron
        # can escape over the barrier. Fixed mode keeps the numbers of run_source.
        photons, kept = float(res.photons), 1.0
        if layered:
            six = float(p_h[6])                         # share of cycles with six holes at the start
            photons = six * photons_release
            kept = math.exp(-r["steps"] * clock.hold_ps / (r["electron_dwell_ns"] * 1000.0))
            photons *= kept

        # [DR] upper value: every electron that enters from the reservoir is counted as a second photon
        p1, p2 = cnt.p1 * (1.0 - r_in), cnt.p2 + r_in * cnt.p1
        mean = p1 + 2.0 * p2
        g2_sig = cnt.g2
        if r_in > 0.0 and mean > 0.0:
            g2_sig = (cnt.g2 * (cnt.p1 + 2.0 * cnt.p2) ** 2 + 2.0 * r_in * cnt.p1) / mean**2
        F_counted = (p1 + 4.0 * p2 - mean**2) / mean if mean > 0.0 else float("nan")
        real = release = align = None
        step_gain = 0.0
        if p["gate"] == "real":
            align = pa.electron_hop(
                pair, height + barrier, float(p["counter_field_kVcm"]), float(p["barrier_sheet_cm2"]),
                electrons=r["electrons"], injector_depth_meV=float(p["injector_depth_meV"]),
                injector_pair=None if r["injector"] is None else r["injector"][0])
            if p["pair_levels"] == "calculated":
                step_gain = align.mismatch_meV
            step_real = r["steps"] * clock.hold_ps + gc.EDGE_RC * float(p["gate_rc_ps"])
            open_ps = max(r["cycle_ps"] - float(p["fill_ps"]) - float(p["wait_ps"]) - step_real
                          - (float(p["removal_ps"]) if released else 0.0), 0.0)
            if released:
                hold = r["steps"] * clock.hold_ps
                release = {"states": states, "hold_ps": hold,
                           "stored_hold": float(np.interp(hold, res.t_ps, res.p_photon))}
            try:
                real = _gate_cycle(r, p, em, T, weight if layered else 1.0, fermi, step_real, open_ps, release, step_gain)
            except ValueError as exc:
                _refuse(f"the real gate cannot be computed: {exc}")
            if not (math.isfinite(real.ratio) and math.isfinite(real.g2)):
                _refuse(f"the gate cycle stores nothing with the step {step_gain:.3g} meV off resonance")
            photons *= real.ratio
            # released: the perfect gate's second photons come on top of those of the gate cycle
            summed = g2_sig + real.g2
            g2_sig = min(summed, 1.0) if released else max(g2_sig, real.g2)
            if step_gain != 0.0 and released and summed >= 1.0:      # not capped: at exactly 1 the corrected overlap
                g2_sig = summed                                      # of the engine divides by zero
            jitter = float(p["jitter_ps"])
            wave = (cavity.kappa_out_ueV, cavity.kappa_int_ueV, clock.open_rise_ps)
            packet = gc.packet_overlap(jitter, *wave)
            # [DR] a photon still in the cavity when the output has closed leaks later, in the removal or in a next cycle.
            # The gate cycle drops it when it restarts its photon count, so it is counted here only. The light that
            # carriers make and lose through the closed output in the removal is real.removal, counted as in g2.
            nxt = 0.0
            if closing > 0.0 and photons_exact > 0.0:
                leak, loss = cavity.kappa_closed_ueV, cavity.kappa_int_ueV
                if leak + loss > 0.0:
                    nxt = float(res.p_photon[-1]) * leak / (leak + loss) / photons_exact
            # [A] early light, light of the removal and of a next cycle are fully distinguishable
            overlap *= (1.0 - real.early - real.removal - nxt) ** 2 * packet
            if step_gain != 0.0 and g2_sig >= 1.0:
                overlap = 0.0
        bg = float(plan.inputs.get("bg_frac", 0.0) or 0.0)
        g2 = 1.0 - (1.0 - bg) ** 2 * (1.0 - g2_sig) if bg > 0.0 else g2_sig

        notes = [
            "one-way: this is a calculation for a device nobody has made; the closed-cavity Q with contacts and the "
            "electrically opened output are assumed, not shown to be buildable",
            (f"one-way: refill time {refill:.3g} ps, calculated for a hole layer of {r['layer'].density_cm2:.3g} cm^-2 "
             f"behind {float(p['layer_spacer_nm']):g} nm of InP ({r['felt_cm2']:.3g} cm^-2 felt under the dot); no "
             "measurement of this process is known") if layered else
            (f"one-way: the refill time is an assumption ({refill:g} ps used; related dots with one or two carriers take "
             f"{_REFILL_RANGE}); 50 ps instead of 5 ps costs about 0.25 photons per cycle"),
            "one-way: g2 counts electrons; a second electron finds one hole less and its line is off the cavity line, so "
            "the photon g2 is lower",
            f"one-way: hole number probabilities P(5) = {p_h[5]:.3f}, P(6) = {p_h[6]:.3f}, P(7) = {p_h[7]:.3f}",
            f"one-way: photons are counted until {res.cycle_ps:.4g} ps after the start of the clock",
            "one-way: the gap that keeps a seventh hole out is assumed; four-band levels of such dots show no gap there",
        ] + list(r["notes"]) + [f"one-way: {n}" for n in res.notes]
        if src is not None:
            notes += [f"one-way: {n}" for n in src.notes]
        if not lo:
            notes.append("one-way: LO phonons are switched off in the electron hop; g2 above 100 K is then too low")
        if one_e and p["drain"] == "edge":
            notes.append("one-way: the injector starts with one electron; the second leaves through the band edge of the "
                         f"emptied reservoir well (rates differ by a factor {ratio:.3g}). This needs a third terminal, a "
                         f"back gate; a design on paper. The injector takes another electron from that well in {r_in:.2g} "
                         "of the cycles; g2 includes this")
        elif one_e:
            notes.append("one-way: the injector starts with one electron; the second leaves through a drain level aligned "
                         f"with it (rates differ by a factor {ratio:.3g}), an ideal case without a worked-out layer stack")
        else:
            if gated:
                notes.append("one-way: the electron contact is a thin well that a third terminal must empty after the fill "
                             f"(Fermi level {float(p['depletion_meV']):g} meV below its band edge); the injector then takes "
                             f"another electron in {r_in:.2g} of the cycles. With two terminals the full well refills the "
                             "injector through its higher levels: see drive.reservoir = one_voltage")
            else:
                shell = "spdf"[max(range(len(res_rates)), key=res_rates.__getitem__)]
                notes.append("one-way: two terminals: the well stays full during the step and refills the injector through "
                             f"its {shell} levels in {r_in:.3g} of the cycles; g2 includes this. A third terminal "
                             "(drive.reservoir = gated) or a smaller drive.offset_meV lowers it")
            if cnt.g2 > 0.02:
                smaller = (", or a smaller injector dot (drive.injector_U_factor about 1.1)"
                           if float(p["injector_U_factor"]) < 1.05 else "")
                notes.append("one-way: an optical phonon lets a second electron in at this temperature; drive.injector = "
                             "one removes it on paper" + smaller)
        if contact_ps <= 0.0:
            notes.append("one-way: no hole contact: nothing replaces the used hole, the run describes a single shot")
        elif contact is not None:
            notes.append(f"one-way: the hole contact stays on ({contact_ps:g} ps through "
                         f"{float(p['layer_spacer_nm']):g} nm of InP): holes come and go, and the electron hops only while "
                         f"six are there; {100.0 * src.holes_at_photon[6]:.1f} % of the photons are made with six holes, "
                         f"and the overlap is that of six holes; calculated, nothing measured. A pause of "
                         f"{float(p['set_ps']):g} ps before the steps lets the hole number settle")
        else:
            notes.append(f"one-way: the used hole is replaced through an always-on tunnel contact in {contact_ps:g} ps "
                         f"during a pause of {float(p['set_ps']):g} ps before the steps; this gives the thermal hole "
                         "number, calculated, nothing measured")
        if r["steps"] == 1 and contact is None:
            notes.append("one-way: one step serves only cycles that start with six holes; use three steps or switch the "
                         "hole contact on")
        if layered:
            notes.append(f"one-way: the layer's holes absorb {r['absorption_ueV']:.3g} ueV within a patch of "
                         f"{float(p['layer_patch_nm']):g} nm radius; Q_closed is the total loss and includes this")
        if res.lost_inside > 0.1 * (res.photons + res.lost_inside):
            run_of = ("in the exact run that starts with six holes; n_ph averages over all hole states"
                      if contact is not None else "in the exact run")
            notes.append(f"one-way: more than one tenth of the photons are lost inside the cavity ({res.lost_inside:.3f} "
                         f"per cycle against {res.photons:.3f} out, {run_of}); raise drive.Q_closed")
        if released and (float(p["open_ps"]) > 0.0 or float(p["close_ps"]) > 0.0):
            if closing > 0.0:
                notes.append(f"one-way: photons and overlap are counted until {float(p['open_ps']):g} ps after the start "
                             f"of the opening and through the closing that follows, in which the output width falls "
                             f"linearly to the leak in {closing:g} ps with the gate at the open level; a photon still in "
                             "the cavity then leaks in the removal or a later cycle and lowers the overlap [A]")
            elif float(p["open_ps"]) > 0.0:
                notes.append(f"one-way: photons and overlap are counted until {float(p['open_ps']):g} ps after the start "
                             "of the opening; the output then closes at once [A]")
            else:
                notes.append("one-way: photons and overlap are counted in the automatic window; the output then closes "
                             f"in {float(p['close_ps']):g} ps with the gate at the open level, and the light of the "
                             "closing itself is not counted [A]")
        if bg > 0.0:
            notes.append("one-way: bg_frac: g2 = 1 - rho^2 (1 - g2_signal), rho = 1 - bg_frac; overlap and n_ph are the "
                         "signal-only values [A]")

        if release is not None and release["feed_missed"] is not None:
            notes.append(f"one-way: real gate: the gate cycle cannot hold the {release['stored_hold']:.4f} stored photons "
                         f"of the exact run at the end of the step; it takes the closest it can, "
                         f"{release['feed_missed']:.4f}")
        if real is not None:
            notes.append(f"one-way: real gate: {real.ratio:.3f} of the photons of a perfect gate; the injector holds "
                         f"its {r['electrons']} electrons at the step in {real.loading:.3f} of the cycles; g2 "
                         f"{real.g2:.3g} counts electrons that hopped early")
            notes.append(f"one-way: real gate: {real.early:.3f} of the light leaves through the closed output during "
                         "fill and wait; g2 counts it and the overlap is multiplied by (1 - that share)^2")
            if real.removal > 0.0:
                notes.append(f"one-way: real gate: {real.removal:.2g} of the light leaves through the closed output in "
                             "the removal; g2 counts it and the overlap counts it with the early light")
            notes.append("one-way: " + gc.jitter_note(jitter, *wave))
            if p["pair_levels"] == "calculated":
                notes.append(f"one-way: real gate: step level {step_gain:.3g} meV off resonance from the calculated "
                             "balance")
            elif abs(align.mismatch_meV) > _PAIR_NOTE_MEV:
                notes.append("one-way: the levels of the two dots are taken to line up at the step; for these dots and "
                             f"this field a simple balance finds them {abs(align.mismatch_meV):.3g} meV apart (error "
                             f"about {pa.ERROR_MEV:g} meV)")
            if r["electrons"] == 2 and real.tilt_share > 0.05:
                notes.append(f"one-way: real gate: the injector loses its second electron through the tilted gate layer "
                             f"during the wait, in {real.tilt_wait_ps:.3g} ps at {float(p['wait_gain_meV']):g} meV; "
                             f"wait ({float(p['wait_ps']):g} ps) and step lose {100.0 * real.tilt_share:.2g} % of the "
                             "pairs; a shorter wait or a level closer to zero helps")

        reasons = []
        if layered and cavity.kappa_int_ueV < r["absorption_ueV"]:
            reasons.append(f"one-way: Q_closed asks for less loss than the hole layer alone causes (E_X / Q_closed = "
                           f"{cavity.kappa_int_ueV:.3g} ueV, layer absorption {r['absorption_ueV']:.3g} ueV)")
        if real is not None and not (real.loading >= 0.1 and real.g2 < 0.5):
            reasons.append(f"one-way: the injector cannot be loaded at this temperature or setting (it holds its "
                           f"{r['electrons']} electrons in {real.loading:.3g} of the cycles and the g2 of the gate cycle is "
                           f"{real.g2:.3g}; at least 0.1 and below 0.5 are needed)")
        contact_ns = float(p["hole_contact_ns"])
        if r["hole_dwell_ns"] < r["period_ns"] and (contact_ns <= 0.0 or contact_ns > 0.1 * r["hole_dwell_ns"]):
            reasons.append(f"one-way: the sixth hole escapes within the cycle (dwell time {r['hole_dwell_ns']:.3g} ns "
                           f"< period {r['period_ns']:.3g} ns at {T:g} K)")
        t_steps_ns = r["steps"] * clock.hold_ps * 1e-3
        if r["electron_dwell_ns"] < t_steps_ns:
            reasons.append(f"one-way: the waiting electron escapes over the barrier within the steps (dwell time "
                           f"{r['electron_dwell_ns']:.3g} ns < {t_steps_ns:.3g} ns at {T:g} K)")
        if pair.lock_meV < 3.0 * r["width_total_meV"]:
            reasons.append(f"one-way: lock {pair.lock_meV:.3g} meV is below three total widths "
                           f"({3.0 * r['width_total_meV']:.3g} meV): the used hole does not move the electron level out "
                           "of reach")
        curve_name = turnstile_drive._WIDTH_CURVES.get(r["material_kind"])
        fwhm = HBAR_MEV_NS * float(rt.gamma_star_ns)
        if curve_name is not None and T > 60.0:
            curve = ts.linewidth_meV(curve_name, T)
            if r["linewidth_ueV"] * 1e-3 < 0.5 * curve:
                reasons.append(f"one-way: the engine linewidth {fwhm:.3g} meV at {T:g} K is below half the "
                               f"{curve_name} linewidth curve ({curve:.3g} meV); set material.gamma_T_model = "
                               "\"lo_phonon\" with material.b_LO_meV, or enter the measured width")
        if released:                # both effects are in the numbers (gate cycle, effective line weight): notes only
            kT = ts.KB_MEV_K * T
            if pair.hole_gap_meV < _HOLE_GAP_KT * kT:
                notes.append(f"one-way: the dot is wide for this temperature: its hole s-p gap "
                             f"{pair.hole_gap_meV:.3g} meV is below {_HOLE_GAP_KT:g} k_B T "
                             f"({_HOLE_GAP_KT * kT:.3g} meV), so the holes are spread over many lines")
            if r["electrons"] == 2 and release["last_electron_meV"] > -_EDGE_KT * kT:
                notes.append(f"one-way: the injector keeps its second electron badly: at the step it lies "
                             f"{release['last_electron_meV']:.3g} meV from the edge of the gate layer, less than "
                             f"{_EDGE_KT * kT:.3g} meV below it; a narrower injector dot holds it better")
        if step_gain != 0.0 and g2_sig >= 1.0:
            reasons.append(f"one-way: with the step {step_gain:.3g} meV off resonance this is no single-photon source "
                           f"(g2 {g2_sig:.3g}); the overlap is given as 0")
        wide = materials.width_note(r["material_kind"], r["gamma_T_model"], T)
        if wide:
            notes.append("one-way: " + wide)
        if not math.isfinite(g2_sig) or not math.isfinite(overlap):
            reasons.append("one-way: no photons, g2 and the overlap are undefined")

        info = dict(
            energies={n: getattr(pair, n) for n in ("U_ee_meV", "U_hh_meV", "U_eh_meV", "U_inj_meV", "V_ee_meV",
                                                    "V_eh_meV", "hole_gap_meV", "inj_gap_meV")},
            lock_meV=pair.lock_meV, per_hole_meV=pair.per_hole_meV, per_electron_meV=pair.per_electron_meV,
            tunnel_meV=pair.tunnel_meV, tunnel_pair_meV=r["tunnel_pair_meV"], barrier_nm=float(p["barrier_nm"]),
            height_nm=r["height_nm"], p_electrons=list(p_e[:6]), p_holes=list(p_h[3:11]),
            p0=cnt.p0, p1=p1, p2=p2,
            injector_refill={"chance": r_in, "rates_per_ns": [1000.0 * v for v in res_rates], "fermi_meV": fermi,
                             "first_meV": first, "mode": "gated" if gated else "one_voltage"}, mean_photon_time_ps=cnt.mean_photon_time_ps, g2=g2_sig,
            overlap=overlap, photons=photons, photons_one_state=res.photons,
            refill_model=p["refill_model"], level_order=p["level_order"] if layered else None,
            layer_density_cm2=r["layer"].density_cm2 if layered else None,
            layer_felt_cm2=r["felt_cm2"], layer_spacer_nm=float(p["layer_spacer_nm"]) if layered else None,
            line_weight=src.line_weight if layered else None, stored_all_states=src.stored if layered else None,
            lo_phonons=[[m.energy_meV, m.huang_rhys] for m in modes] if lo else [], injector=p["injector"],
            emptying_ratio=ratio, residue=float(p["residue"]) if r["electrons"] == 1 else None,
            electron_dwell_ns=r["electron_dwell_ns"], electron_kept=kept, lock_bare_meV=bare.lock_meV,
            lock_screened_meV=pair.lock_meV if layered else None, stored_at_open=res.stored_at_open,
            lost_inside=res.lost_inside, lost_electron=res.lost_electron, not_injected=res.not_injected,
            left_at_end=res.left_at_end, p_loaded_starts=res.p_loaded,
            steps=r["steps"], levels_meV=list(clock.levels_meV), hold_ps=clock.hold_ps,
            shift_meV=shift_open if released else clock.shift_meV,
            shift_ps=clock.shift_ps, open_delay_ps=clock.open_delay_ps, open_rise_ps=clock.open_rise_ps,
            cycle_ps=res.cycle_ps, fill_ps=float(p["fill_ps"]), set_ps=float(p["set_ps"]),
            period_used_ps=r["cycle_ps"], drain=p["drain"] if one_e else None,
            edge_meV=float(p["edge_meV"]) if one_e and p["drain"] == "edge" else None,
            hole_contact_ns=float(p["hole_contact_ns"]),
            holes_at_photon=list(src.holes_at_photon[5:8]) if contact is not None else None,
            layer_absorption_ueV=r["absorption_ueV"], period_ns=r["period_ns"], hole_dwell_ns=r["hole_dwell_ns"],
            refill_ps=refill, g_ueV=cavity.g_ueV, kappa_out_ueV=cavity.kappa_out_ueV,
            loss_ueV=cavity.kappa_int_ueV, leak_ueV=cavity.kappa_closed_ueV, mixture=p["mixture"])
        if real is not None:
            info["gate"] = dict(ratio=real.ratio, loading=real.loading, g2=real.g2, stored=real.stored,
                                stored_ideal=real.stored_ideal, step_ps=step_real, early=real.early,
                                jitter_factor=packet, removal=real.removal)
            info.update(pair_mismatch_meV=align.mismatch_meV, pair_needed_field_kVcm=align.needed_field_kVcm,
                        pair_needed_sheet_cm2=align.needed_sheet_cm2)
        if released:
            info["release"] = dict(
                open_gain_meV=open_gain, field_shift_meV=shift_open, line_weight=weight, six_holes=six,
                exact_shift_meV=shift_open, open_ps=float(p["open_ps"]), close_ps=float(p["close_ps"]),
                photons_exact=photons_exact, overlap_exact=float(res.overlap),
                photons=photons_release, overlap=overlap, stored_hold=release["stored_hold"],
                last_electron_meV=release["last_electron_meV"], removal_ps=float(p["removal_ps"]), next=nxt)
        extra = {"beta": 1.0, "phonons_exact": True, "p_loaded": p1 + p2, "g2_signal": g2_sig,
                 "F_counted": F_counted, "oneway": turnstile_drive._json(info), "notes": notes}
        return SolverResult(g2_0=float(g2), n_ph=float(photons), I_single=float(overlap), inversion=None,
                            extra=extra, valid=not reasons, reasons=tuple(reasons))

    def eta_seconds(self, plan, n_points):
        p = plan.inputs.get("oneway") or {}
        base = 15.0 if p.get("mixture") == "exact" else 2.0
        return (base + (6.0 if p.get("refill_model") == "layer" else 0.0)) * max(1, int(n_points))
