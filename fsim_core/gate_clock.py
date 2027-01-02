"""The real gate of the two electrical sources: one clock cycle with a finite gate voltage.

The drives' own solvers assume a perfect gate: the injector dot A holds exactly its carriers and none hops early. This
module follows the carriers through the voltage edges of a real gate. It is a master equation on (carriers in A 0..3,
extra carriers in B 0..2, photons in the closed cavity 0..2, photons that have left the closed output 0..2) through fill,
wait, step and opening, repeated until the cycle is periodic [DR]. A carrier is an electron or a hole, depending on the
drive. The carriers that B keeps are not followed one by one: their number is thermal in each phase. Calculated, nothing
measured.

The closed output leaks: of the loss of the closed cavity the part Dots.leak_ueV goes out through the output. Such light
is counted from one opening to the next, during fill, wait, step and removal. `early` is the share of it that left in the
fill and the wait among all light.

Levels are given as the gain of a carrier that hops from A to B (meV): 0 in the step (resonance), positive in the fill
(A lies above B), negative in the wait. A voltage edge follows E(t) = E_to + (E_from - E_to) exp(-t / RC).

The open level, the dipole length, a removal phase, the lines of B and the counting of g2 are arguments of run(); the
defaults are the module constants and the plain cycle.

Photons per cycle = the drive's ideal photons x ratio, ratio = stored photons of this cycle / stored photons of the same
cycle with an ideal gate. g2 = 2 P(2) / mean^2 on the photons that left early plus the photons and carriers in B at the
opening. packet_overlap is the loss of overlap from a timing error of the opening.

Units: meV, ps, nm, K.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.linalg import expm

from . import hole_layer as hl
from . import injector_reservoir as ir
from . import onehole_source as oh
from . import oneway_source as osm

HBAR = osm.HBAR_MEV                  # meV ps
KB = osm.KB_MEV                      # meV / K

_NA, _NB, _NM, _NE = 4, 3, 3, 3
_BLOCK = _NA * _NB * _NM
_SIZE = _BLOCK * _NE                  # one block per number of photons that have left the closed output
_a, _b, _m = (np.array(v) for v in zip(*[(a, b, m) for a in range(_NA) for b in range(_NB) for m in range(_NM)]))
_A, _B, _M = (np.tile(v, _NE) for v in (_a, _b, _m))
_E = np.repeat(np.arange(_NE), _BLOCK)

EDGE_RC = 4.0                        # a voltage edge is followed for 4 RC; the step is longer by this than the drive's
OPEN_GAIN = -20.0                    # [E] meV, level of A against B while the output is open
FIELD_SHIFT_NM = 0.4                 # [E] dipole length: the line of B moves by this times the change of the field
SP_CHANNEL = 0.1                     # [E] s carrier of A into the p shell of B, relative to the direct hops
STRAY_PER_ESCAPE = 0.07              # [E] chance per escaping carrier that B catches it
# [E] InAs hop line: the layer noise falls linearly to zero below this energy. An estimate: it stands for fluctuations of the
# charge layers that are slow compared with the hop, which only shift the levels for a whole cycle and supply no hop energy.
_LAYER_CUT_MEV = 2.0
_SLICE_PS = 2.0                      # [A: numerical] longest slice of a voltage edge and of the step
_SAMPLES = 16                        # [A: numerical] levels averaged within a slice
_G_DEG = (1.0, 2.0, 1.0, 4.0)        # ground states of A with 0, 1, 2, 3 carriers (s, s2, s2 p)
_FEED_RANGE = (0.02, 4.0)            # [A: numerical] factors on g^2 of the feed that calibrate_feed looks at
_GOLDEN = 0.5 * (1.0 + math.sqrt(5.0))

# the charge layers next to the two dots: density cm^-2, mass, thickness nm, collision width meV
GATE_ELECTRONS = (2.5e11, 0.06, 8.0, 4.0)     # [DR] gate layer of the InGaAsP stack in the fill (self-consistent profile)
GATE_CONFINEMENT_MEV = 41.0                   # [DR] its lowest level above the band edge in the fill (same profile)
GATE_ELECTRONS_NM = 10.4                      # [E] centre of that layer to centre of A, on the far side from B
N_LAYER = (6e11, 0.045, 5.0, 5.0)             # [E] electron layer that supplies the electrons of B of the InAs stack
N_LAYER_NM = 8.8                              # [E] its distance from B
WELL_HOLES = (1e11, 0.1, 6.0, 5.0)            # [E] hole layer behind A of the InAs stack
WELL_HOLES_NM = 4.5                           # [E] its distance from A
_B_ABOVE = 23.0                               # [E] meV, Fermi level above the 6th electron (InAs)
_LATERAL_SHARE = 0.35                         # [E] share of the lateral confinement energy added to the hole depth of A
_THIRD_U = 0.73                               # [E] charging of the third hole of A over U_A, per other hole

# loss of A's electrons through the tilted, emptied gate layer (InGaAsP stack). Units meV, nm, ps
_H2M = 38.09982                                # [DR] hbar^2 / (2 m0), meV nm^2
_TILT_FIELD = (1.8, 14.0)                      # [DR] field at the dots, meV per nm: 1.8 - level / 14
_TILT_BARRIER = (0.075, 3.2, 257.0, 175.0)     # [E] InAlAs: mass, thickness nm, above InP; layer edge below InP, meV
_TILT_LAYER_MASS = 0.045                       # [E] mass in the emptied layer
_TILT_DEPTH_REF_MEV = -17.0                    # [DR] depth at which the barrier gives the fill contact's time
_TILT_SPREAD_MEV = (80.0, 640.0)               # [E] exponential spread of the energy of the electrons; its upper limit
_TILT_REACH_NM = 60.0                          # [E] an exit point farther than this from the layer's face is not counted
# [DR] an outgoing wave integrated without the WKB approximation gives a 2 to 3 times slower loss
_TILT_WAVE = 0.4
_TILT_NODES = np.polynomial.legendre.leggauss(64)     # [A: numerical]


def params(defaults):
    """ParamSpecs of the gate choice and of the real gate, in the order of `defaults` = {name: (value, tag, source)}."""
    from .compose.params import ParamSpec

    text = {
        "fill_ps": ("ps", r"t_{\mathrm{fill}}", 50.0, 5000.0,
                    "Length of the fill, in which the reservoir loads the injector dot. Counts in the cycle length."),
        "wait_ps": ("ps", r"t_{\mathrm{wait}}", 0.0, 3000.0,
                    "Pause between the fill and the step, with the reservoir emptied. Counts in the cycle length."),
        "gate_rc_ps": ("ps", r"\tau_{RC}", 0.01, 100.0,
                       "Time constant with which the gate voltage follows its switching. The step lasts four of these "
                       "longer than the entered step."),
        "fill_gain_meV": ("meV", r"E_{\mathrm{fill}}", -200.0, 300.0,
                          "Energy a carrier would gain by hopping from the injector to the dot during the fill. Far from "
                          "zero keeps it from hopping early."),
        "wait_gain_meV": ("meV", r"E_{\mathrm{wait}}", -200.0, 300.0,
                          "Energy a carrier would gain by hopping from the injector to the dot during the pause. "
                          "Negative: the hop has to take up energy."),
        "fill_contact_ps": ("ps", r"\tau_{\mathrm{cA}}", 0.1, 1000.0,
                            "Time in which the reservoir puts one carrier into a free place of the injector dot."),
        "escape_per_ns": ("1/ns", r"\gamma_{\mathrm{esc}}", 0.0, 100.0,
                          "Rate at which one carrier waiting in the injector dot is lost over a barrier, beyond what the "
                          "reservoir takes back."),
        "off_line_life_ns": ("ns", r"\tau_{\mathrm{off}}", 0.0, 1000.0,
                             "Life of a carrier that has arrived in the dot early and waits there with the line off the "
                             "cavity. 0 = the dot's radiative lifetime."),
        "layer_sink": ("1", r"s_{\mathrm{sink}}", 0.0, 10.0,
                       "Share of the energy that the nearby charge layers take up in an early hop: 1 = as calculated, "
                       "0 = switched off."),
        "tilt_loss": ("1", r"s_{\mathrm{tilt}}", 0.0, 10.0,
                      "How fast electrons of the injector leak out through the tilted, emptied layer: 1 = as calculated, "
                      "0 = switched off."),
        "seventh_meV": ("meV", r"E_{76}", 40.0, 80.0,
                        "Energy of the seventh electron of the dot above the sixth: the gap between the p and d shells. "
                        "With calculated levels the solved distance is used instead."),
        "wait_depth_meV": ("meV", r"E_{\mathrm{depth}}", 20.0, 90.0,
                           "How far the second hole of the injector lies below the band edge of the emptied layer between "
                           "fills. The first level is never put less than 60 meV below that edge, so small values give "
                           "the same result."),
        "jitter_ps": ("ps", r"\sigma_{t}", 0.0, 20.0,
                      "Root-mean-square timing error of the opening, independent from cycle to cycle. It lowers the "
                      "overlap of two photons."),
    }
    out = []
    for name, (value, tag, source) in defaults.items():
        if name == "gate":
            out.append(ParamSpec(
                name, "", value, lo=None, hi=None, scale="lin", tag=tag, source=source, tex=r"\mathrm{gate}",
                choices=("ideal", "real"), sweepable=False,
                help="Ideal: the injector dot always holds its carriers and none hops early. Real: the gate voltage "
                     "moves the levels in a finite time; carriers hop early and the injector is sometimes loaded wrong."))
            continue
        unit, tex, lo, hi, help_ = text[name]
        out.append(ParamSpec(name, unit, value, lo=lo, hi=hi, scale="lin", tag=tag, source=source, help=help_, tex=tex,
                             choices=None, sweepable=True, visible_if={"gate": ["real"]}))
    return out


def layer(spec, eps_r):
    """HoleLayer (also used for electron layers) from one of the tuples above."""
    density, mass, width, collision = spec
    return hl.HoleLayer(density_cm2=density, mass=mass, width_nm=width, collision_meV=collision, eps_r=eps_r,
                        distance_nm=8.5)


@lru_cache(maxsize=8)
def sink_density(width_nm, height_nm, layers, T_K, layer_sink):
    """layer_sink x layer_noise, for hop_rates(extra_density=...); None when the layers are switched off."""
    if not layer_sink > 0.0:
        return None
    E, J = hl.layer_noise(width_nm, height_nm, layers, T_K)
    J = layer_sink * J
    E.setflags(write=False)
    J.setflags(write=False)
    return E, J


def hole_line(T_K, linewidth_ueV, extra_width_meV, distance_nm, extra=None, length_nm=5.0, e14=0.045):
    """onehole_source.hole_line with a further spectral density extra = (E_meV, J_per_ps) of charge layers added
    [DR]."""
    if extra is None:
        return oh.hole_line(T_K, linewidth_ueV, extra_width_meV, distance_nm=distance_nm, length_nm=length_nm, e14=e14)
    oh._positive("e14", e14)
    hbar, e, eps0 = 1.054571817e-34, 1.602176634e-19, 8.8541878128e-12
    D, eps, rho, cl, ct = 2.0 * e, 14.0, 5300.0, 4400.0, 2600.0                       # [E] as hole_line
    d, l, sz = distance_nm * 1e-9, length_nm * 1e-9, 0.5e-9
    u, wu = np.polynomial.legendre.leggauss(80)
    mu, wu = 0.5 * (u + 1.0), 0.5 * wu
    w = np.linspace(0.02, 60.0, 3000)                                                 # rad / ps
    ws = w * 1e12

    def form(c):
        q = ws[:, None] / c
        return (2.0 * (1.0 - np.cos(q * d * mu)) * np.exp(-q**2 * (1.0 - mu**2) * l**2 / 2.0
                                                          - q**2 * mu**2 * sz**2)) @ wu

    fl, ft = form(cl), form(ct)
    J_dp = D**2 / (4.0 * np.pi**2 * rho * hbar * cl**5) * ws**3 * fl
    J_pz = ((e * e14 / (eps0 * eps)) ** 2 / (4.0 * np.pi**2 * rho * hbar) * ws
            * (12.0 / 35.0 / cl**3 * fl + 16.0 / 35.0 / ct**3 * ft))
    E_ac, J_ac = osm.HBAR_MEV * w, (J_dp + J_pz) * 1e-12
    E_x, J_x = extra
    J_x = J_x * np.minimum(E_x / _LAYER_CUT_MEV, 1.0)         # [E] the slowest fluctuations of the layers are left out
    E = np.union1d(E_ac, E_x)
    J = np.interp(E, E_ac, J_ac, right=0.0) + np.interp(E, np.r_[0.0, E_x], np.r_[0.0, J_x], right=0.0)
    return osm.hop_rates(None, T_K, linewidth_ueV, extra_width_meV, 5.0, extra_density=(E, J),
                         lo_modes=(osm.LOMode(43.0, 0.077), osm.LOMode(30.0, 0.028)))


def electron_store(T_K, lever, pull_p_meV, pull_d_meV, seventh_meV, eighth_meV, places=None, hole_pull=(0.0, 0.0),
                   above_meV=_B_ABOVE):
    """stored(level) of the InAs stack: (shifts, weights) over 5, 6, 7, 8 electrons in B [DR, E]. lever = distance of
    the supplying layer from B over the distance from A to B: the electron level of B moves by -lever x level.

    pull_p_meV, pull_d_meV = attraction of the hole in B to a p and to a d electron minus that of the same hole still in
    A: the hop gains pull_p less with five electrons and pull_d more with each electron above six [DR]. seventh_meV =
    seventh electron above the sixth, eighth_meV = eighth above the seventh.

    places = (p places, d places) counts the ways to fill the shells: the numbers 5, 6, 7, 8 then weigh p : 1 : d :
    d (d - 1) / 2 times their Boltzmann factors. None: one way each. hole_pull = (V_p, V_d), the attraction of one hole
    in A to a p and to a d electron of B: it lowers the energy of the 6th electron by V_p and of the 7th and 8th by
    V_d. above_meV = Fermi level above the 6th electron at level 0."""
    kT = KB * T_K
    shifts = np.array([-pull_p_meV, 0.0, pull_d_meV, 2.0 * pull_d_meV])
    seventh = seventh_meV - above_meV
    pull = np.array([hole_pull[0], hole_pull[1], hole_pull[1]])
    ways = None
    if places is not None:
        p, d = places
        ways = np.log([p, 1.0, d, 0.5 * d * (d - 1)])

    def stored(level):
        E = np.array([-above_meV, seventh, seventh + eighth_meV]) - lever * level - pull
        # log weights: the ratios of neighbouring numbers, exp(-E / kT), overflow at a few kelvin
        log_w = np.concatenate([[0.0], np.cumsum(-E / kT)])
        if ways is not None:
            log_w = log_w + ways
        w = np.exp(log_w - log_w.max())
        return shifts, w / w.sum()

    return stored


def hole_store(pair, T_K, tau_ps, lever):
    """stored(level) of the InGaAsP stack: thermal hole numbers of B with the contact's Fermi level moved by
    lever x level from the middle of the six-hole plateau (lever = layer - B over A - B) [DR]."""
    mid = osm.middle_meV(pair)

    def stored(level):
        p = osm.contact_holes(pair, osm.HoleContact(tau_ps=tau_ps, fermi_meV=mid + lever * level), T_K, 2)
        N = np.arange(p.size)
        return pair.per_hole_meV * (N - 6.0), p

    return stored


@lru_cache(maxsize=256)
def tilt_loss(level, depth_meV, contact_ps, fill_gain_meV):
    """Rate per ps and electron at which A loses an electron through the emptied gate layer into the empty states a few
    nm below its top face [DR]. level = gain of a hop (meV), which sets the field; depth_meV = how far the electron's
    level lies below the band edge of that layer at its top face; contact_ps = the fill contact's time, reached at the
    field of fill_gain_meV. No reverse rate: the states are empty."""
    mass, thick, above, below = _TILT_BARRIER
    spread, top = _TILT_SPREAD_MEV
    field = lambda E: _TILT_FIELD[0] - E / _TILT_FIELD[1]
    u, wu = _TILT_NODES

    def barrier(D, F):
        x = 0.5 * thick * (u + 1.0)
        V = np.maximum(np.asarray(D)[..., None] + above + below + F * x, 0.0)
        return thick * (np.sqrt(mass * V / _H2M) @ wu)          # 2 x integral over the thickness

    F = field(level)
    # beyond D + e = 0 the electron must also cross the layer, up to _TILT_REACH_NM; the integrand has a kink there
    kink = -depth_meV
    end = min(top, kink + max(F, 0.0) * _TILT_REACH_NM)
    cuts = [0.0, min(max(kink, 0.0), top), max(end, 0.0)]
    ref = barrier(_TILT_DEPTH_REF_MEV, field(fill_gain_meV))
    total = 0.0
    for lo, hi in zip(cuts, cuts[1:]):
        if not hi > lo:
            continue
        e = 0.5 * (hi - lo) * (u + 1.0) + lo
        D = depth_meV + e
        s = barrier(D, F) - ref
        if F > 0.0:
            s = s + 4.0 / 3.0 * math.sqrt(_TILT_LAYER_MASS / _H2M) * np.maximum(D, 0.0) ** 1.5 / F
        total += 0.5 * (hi - lo) * float(np.exp(-s - e / spread) @ wu) / spread
    return _TILT_WAVE / contact_ps * total


def over_barrier(T_K, energy_meV):
    """Rate per ps of a thermal escape over a barrier: kT / h x exp(-E / kT) [E: prefactor of transition-state theory]."""
    kT = KB * T_K
    return kT / (2.0 * math.pi * HBAR) * math.exp(-max(energy_meV, 0.0) / kT)


def over_barrier_rates(T_K, depth_meV, lateral_meV, U_meV, gap_meV):
    """Rates per ps at which A with 1, 2, 3 holes loses one over the top of the barrier [E]. depth_meV = first hole level
    of A below the barrier's band edge and lateral_meV its lateral confinement energy, both of the level solver; U_meV =
    charging energy and gap_meV = s-p gap of A."""
    first = depth_meV + _LATERAL_SHARE * lateral_meV
    third = first - gap_meV - 2.0 * _THIRD_U * U_meV
    return (over_barrier(T_K, first), over_barrier(T_K, first - U_meV), min(over_barrier(T_K, third), 1.0))


def packet_overlap(sigma_ps, out_ueV, loss_ueV, rise_ps, dt_ps=0.05):
    """Mean overlap of two photons whose openings are each moved by a Gaussian timing error of sigma_ps rms [DR]. Wave
    packet of a stored photon: amplitude sqrt(k_out(t)) exp(-int (k_out + k_loss) dt / 2), the output rising linearly to
    out_ueV in rise_ps. The overlap at a shift tau is the squared autocorrelation; tau is Gaussian with sigma sqrt(2)."""
    if not sigma_ps > 0.0:
        return 1.0
    k_out, k_loss = out_ueV * 1e-3 / HBAR, loss_ueV * 1e-3 / HBAR
    n = int(math.ceil((rise_ps + 25.0 / (k_out + k_loss) + 12.0 * sigma_ps) / dt_ps))
    t = (np.arange(n) + 0.5) * dt_ps
    ko = k_out * (np.minimum(t / rise_ps, 1.0) if rise_ps > 0.0 else np.ones(n))
    a = np.sqrt(ko) * np.exp(-0.5 * np.cumsum(ko + k_loss) * dt_ps)
    a /= math.sqrt(float(a @ a))
    ac = np.fft.irfft(np.abs(np.fft.rfft(a, 2 * n)) ** 2)[:n]
    tau = t - 0.5 * dt_ps
    w = np.exp(-tau**2 / (4.0 * sigma_ps**2))
    w[0] *= 0.5
    return float(w @ ac**2 / w.sum())


def jitter_note(sigma_ps, out_ueV, loss_ueV, rise_ps):
    """The note of a result about the timing error of the opening."""
    if sigma_ps > 0.0:
        lost = 100.0 * (1.0 - packet_overlap(sigma_ps, out_ueV, loss_ueV, rise_ps))
        return (f"A timing error of {sigma_ps:g} ps rms on the opening takes {lost:.2g} % of the overlap of two photons; "
                "it is in the overlap given here.")
    lost = 100.0 * (1.0 - packet_overlap(2.0, out_ueV, loss_ueV, rise_ps))
    return (f"The clock is taken as perfect. Two photons lose about {lost:.2g} % of their overlap at 2 ps of timing error "
            "with this opening.")


# the doped layer behind the dots of the InAs stack, the gate's other plate and the supply of B's electrons. Numbers from the
# solved stack of .workers/set/gate/four_stack_don.py (four.md part 5), donors in cm^-2, level = gain of the hop (meV)
_DONOR_SHIFT_CM2 = 4.5e10            # [DR] donors behind the n layer minus the electrons left there at level 0
_GATE_LAYER_EXTRA_CM2 = 1.5e11       # [DR] electrons of the gate layer at level 0 minus its donors
# [DR] Gauss's law with eps 12.5: electrons per cm^2 per meV = 1 / (this x distance between the dot centres in nm). It gives
# the solved stack at the card's 8.82 nm. The first table (four.md) belongs to a stack with 6.75 nm between the dots, which
# is the distance taken when none is given
_GAUSS_MEV_NM_CM2 = 1.4476e-11
_FIRST_TABLE_NM = 6.75
_RC_TIMES_ELECTRONS = 18.0 * 3.11e11  # [E] ps cm^-2: 18 ps with the 3.11e11 left at -12.3 meV of 5e11 donors (four.md part 5)
LEAST_ELECTRONS_CM2 = 5e10           # [A] fewer left than this: the layer is taken as empty


def _electrons_per_meV(distance_nm):
    return 1.0 / (_GAUSS_MEV_NM_CM2 * distance_nm)


def layer_electrons(donors_cm2, level_meV, distance_nm=_FIRST_TABLE_NM):
    """Electrons per cm^2 left in the doped layer behind the dots at a level of the clock [DR]; negative = it ran out
    before. distance_nm = between the dot centres."""
    return donors_cm2 - _DONOR_SHIFT_CM2 + _electrons_per_meV(distance_nm) * level_meV


def lowest_level_meV(donors_cm2, distance_nm=_FIRST_TABLE_NM):
    """Lowest level at which LEAST_ELECTRONS_CM2 are still left behind the dots [DR]."""
    return (LEAST_ELECTRONS_CM2 - donors_cm2 + _DONOR_SHIFT_CM2) / _electrons_per_meV(distance_nm)


def gate_layer_electrons(donors_cm2, level_meV, distance_nm):
    """Electrons per cm^2 left in the doped gate layer at a level of the clock: the other plate, it loses them at a high
    level [DR]."""
    return donors_cm2 + _GATE_LAYER_EXTRA_CM2 - _electrons_per_meV(distance_nm) * level_meV


def highest_level_meV(donors_cm2, distance_nm):
    """Highest level at which LEAST_ELECTRONS_CM2 are still left in the gate layer [DR]."""
    return (donors_cm2 + _GATE_LAYER_EXTRA_CM2 - LEAST_ELECTRONS_CM2) / _electrons_per_meV(distance_nm)


def gate_time_ps(level_meV, distance_nm, donors_cm2=0.0, gate_donors_cm2=0.0):
    """Time constant of the gate between the step (level 0) and a level: the mean of the constants of the doped layers
    whose donors are given (behind the dots, gate layer), each with the fewer electrons it has at the two ends [E]."""
    left = []
    if donors_cm2 > 0.0:
        left.append(min(layer_electrons(donors_cm2, E, distance_nm) for E in (0.0, level_meV)))
    if gate_donors_cm2 > 0.0:
        left.append(min(gate_layer_electrons(gate_donors_cm2, E, distance_nm) for E in (0.0, level_meV)))
    # [DR] a volt moves the level by 91 meV above the step and by 78 meV below it, so more charge moves above it
    charge = 91.0 / 78.0 if level_meV > 0.0 else 1.0
    return charge * sum(layer_rc_ps(n) for n in left) / len(left)


def layer_rc_ps(electrons_cm2):
    """Time constant of the gate when the layer's sheet resistance goes as 1 / electrons left [E]."""
    return _RC_TIMES_ELECTRONS / electrons_cm2


# [DR, E] closed-cavity loss of 5e11 electrons per cm2 behind the dots and in the gate layer, ueV: 5.7e-7 and 3.3e-7 of 1/Q
# at 0.8 eV, for an absorption cross-section of 3e-18 cm2 per electron [E, 1e-18 to 6e-18]
_SHEET_LOSS_UEV = (0.456, 0.264)


def donor_loss_ueV(donors_cm2, gate_donors_cm2=0.0):
    """Extra loss of the closed cavity from the electrons that the two doped layers hold at level 0, where the photon is
    stored, above the 5e11 each that Q_closed contains [DR]. A layer with 0 donors is not counted. Before 27 Dec 2026 the
    value was ten times too low (0.046 instead of 0.456 ueV per 5e11)."""
    behind = layer_electrons(donors_cm2, 0.0) if donors_cm2 > 0.0 else 0.0
    gate = gate_layer_electrons(gate_donors_cm2, 0.0, _FIRST_TABLE_NM) if gate_donors_cm2 > 0.0 else 0.0
    return sum(loss * max(n - 5e11, 0.0) / 5e11 for loss, n in zip(_SHEET_LOSS_UEV, (behind, gate)))


@dataclass(frozen=True)
class Contact:
    """The reservoir of A. fill / rest = the Fermi level above the well's band edge during the fill and otherwise. In the
    fill A's first level is fill_first or, with fill_first = None, it is put where it loads best. Outside the fill its
    first level lies rest_first above that edge, or, with rest_first = None, it follows the gate: first level of the
    fill + offset + lever x (fill gain - gain of the phase). offset = lowest level of the supplying layer in the fill
    above its band edge, which it loses afterwards."""
    fill_fermi_meV: float
    rest_fermi_meV: float
    rest_first_meV: float = None
    lever: float = 0.0
    offset_meV: float = 0.0
    mass_ratio: float = 1.0
    fill_first_meV: float = None


@dataclass(frozen=True)
class Dots:
    """The two dots and their surroundings as the gate cycle needs them."""
    carriers: int                    # carriers A holds with an ideal gate
    U_A_meV: float                   # charging energy of A
    gap_A_meV: float                 # s-p gap of A
    gap_B_meV: float                 # s-p gap of B for the hopping carrier
    dgap_meV: float                  # p carrier of A into the p shell of B: gain above that of an s carrier
    U_BB_meV: float                  # two hopped carriers in B
    V_AB_meV: float                  # carrier in A with one in B
    tunnel_meV: float
    tunnel_p_meV: float              # tunnel coupling of the p level of A
    line: object                     # oneway_source.HopRates of the hop
    optical: object                  # HopRates of the dot-cavity exchange
    g_ueV: float
    line_weight: float
    loss_ueV: float                  # internal loss of the closed cavity
    distance_nm: float               # centre of A to centre of B
    stored: Callable = field(compare=False)        # stored(level) -> (shifts meV, weights)
    contact: Contact = None
    lifetime_ns: float = 1.0         # radiative lifetime of the dot
    leak_ueV: float = 0.0            # part of loss_ueV that goes out through the closed output
    out_ueV: float = None            # open output; None = every photon at the opening counts as leaving
    over_barrier: tuple = ()         # per ps: A with 1, 2, 3 carriers loses one over the top of the barrier
    six_index: int = None            # place in stored(level) of the only number of carriers of B that makes light


@dataclass(frozen=True)
class Gate:
    fill_ps: float
    wait_ps: float
    rc_ps: float
    fill_gain_meV: float
    wait_gain_meV: float
    fill_contact_ps: float
    escape_per_ns: float = 0.0
    off_line_life_ns: float = 0.0    # 0 = the dot's radiative lifetime
    tilt_loss: float = 0.0           # factor on tilt_loss() for a contact that follows the gate; 0 = off


@dataclass(frozen=True)
class GateResult:
    ratio: float                     # stored photons of the real cycle over those of the ideal gate
    g2: float
    loading: float                   # chance that A holds its carriers when the step starts
    stored: float
    stored_ideal: float
    at_step: tuple                   # state probabilities at the start of the step (a, b, m), periodic cycle
    at_open: tuple                   # the same at the opening
    early: float = 0.0               # share of all light that left through the closed output in fill and wait
    removal: float = 0.0             # share of all light that left through the closed output in the removal
    tilt_share: float = 0.0          # share of A's pairs lost through the tilted gate layer in wait and step
    tilt_wait_ps: float = math.inf   # time in which that loss takes a pair at the wait's level


def _idx(a, b, m):
    """Index in the first block, no photon has left."""
    return (a * _NB + b) * _NM + m


def _move(G, i, j, rate):
    """rate from state i to state j."""
    np.add.at(G, (j, i), rate)
    np.add.at(G, (i, i), -rate)


@lru_cache(maxsize=16)
def _contact_rates(T_K, fermi, first, U, gap, fill_ps, mass_ratio):
    """(rin[a], rout[a]) per ps of the carrier number a of A. In: injector_reservoir (all shells and phonon
    satellites); out: detailed balance with the ground-state energies of A [DR]."""
    res = ir.Reservoir(fermi, fill_ps=fill_ps, fill_level_meV=3.0 + U, mass_ratio=mass_ratio)
    third = ((first + gap + 2 * 0.81 * U, 4, 1), (first + 2 * gap + 2 * 0.69 * U, 6, 2),
             (first + 3 * gap + 2 * 0.69 * U, 8, 3))                                    # [A] as ir.places
    rin = [math.fsum(ir.refill_rates(res, ir.places(first, U, gap, electrons_left=0), gap, T_K)),
           math.fsum(ir.refill_rates(res, ir.places(first, U, gap, electrons_left=1), gap, T_K)),
           math.fsum(ir.refill_rates(res, third, gap, T_K)), 0.0]
    Eadd = (first, first + U, first + gap + 2 * 0.81 * U)
    rout = [0.0] + [rin[n] * _G_DEG[n] / _G_DEG[n + 1] * math.exp(min((Eadd[n] - fermi) / (KB * T_K), 600.0))
                    for n in range(3)]
    return tuple(rin), tuple(rout)


@lru_cache(maxsize=16)
def fill_first_meV(T_K, fermi, U, gap, fill_ps, mass_ratio, carriers):
    """First level of A in the fill that holds `carriers` best after 600 ps, starting with one or none [DR]."""
    best, first_best = -1.0, 3.0 - gap
    for e_p in range(-40, 41, 2):                   # p level above the well's edge
        first = float(e_p) - gap
        rin, rout = _contact_rates(T_K, fermi, first, U, gap, fill_ps, mass_ratio)
        M = np.zeros((4, 4))
        for n in range(3):
            _move(M, n, n + 1, rin[n])
            _move(M, n + 1, n, rout[n + 1])
        P = expm(M * 600.0) @ np.array([0.5, 0.5, 0.0, 0.0])
        if P[carriers] > best:
            best, first_best = float(P[carriers]), first
    return first_best


class _Cycle:
    def __init__(self, dots, gate, T_K, early_hops, open_gain=OPEN_GAIN, dipole_nm=FIELD_SHIFT_NM, line=None):
        self.d, self.g, self.T, self.early = dots, gate, T_K, early_hops
        self.dipole_nm, self.line = dipole_nm, line
        d, c = dots, dots.contact
        first = c.fill_first_meV if c.fill_first_meV is not None else fill_first_meV(
            T_K, c.fill_fermi_meV, d.U_A_meV, d.gap_A_meV, gate.fill_contact_ps, c.mass_ratio, d.carriers)
        args = (d.U_A_meV, d.gap_A_meV, gate.fill_contact_ps, c.mass_ratio)
        self.fill_con = _contact_rates(T_K, c.fill_fermi_meV, first, *args)

        def rest(level):
            """Contact rates at a level and the loss rate of a pair through the tilted gate layer."""
            at = c.rest_first_meV
            follows = at is None
            if follows:
                at = first + c.offset_meV + c.lever * (gate.fill_gain_meV - level)
            rin, rout = _contact_rates(T_K, c.rest_fermi_meV, at, *args)
            if not (follows and gate.tilt_loss > 0.0):
                return (rin, rout), 0.0
            one, two = (gate.tilt_loss * tilt_loss(level, -(at + n * d.U_A_meV), gate.fill_contact_ps,
                                                   gate.fill_gain_meV) for n in (0, 1))
            # [DR] three carriers: the rate of two
            return (rin, (rout[0], rout[1] + one, rout[2] + 2.0 * two, rout[3] + 2.0 * two)), 2.0 * two

        (self.wait_con, self.wait_tilt), (self.step_con, self.step_tilt), (self.open_con, _) = (
            rest(E) for E in (gate.wait_gain_meV, 0.0, open_gain))
        life = gate.off_line_life_ns or d.lifetime_ns
        self.lost_per_ps = 1e-3 / life
        self.kc = d.loss_ueV * 1e-3 / HBAR
        self.kl = min(d.leak_ueV, d.loss_ueV) * 1e-3 / HBAR
        self._channels()

    def _channels(self):
        """Forward hops (from, to, shift of the gain, weight) and back hops [DR]. Level 0 lines up the hop of the first of
        the carriers that A holds with an ideal gate."""
        d = self.d
        L = d.U_A_meV - d.V_AB_meV
        zero = L if d.carriers == 1 else 0.0        # with two the hop 2 -> 1 is at level 0, with one the hop 1 -> 0
        lock = d.U_BB_meV - d.V_AB_meV
        t2, t2p = d.tunnel_meV**2, d.tunnel_p_meV**2
        w_sp = SP_CHANNEL * d.tunnel_meV * d.tunnel_p_meV
        F, K = [], []
        for a in range(1, _NA):
            for b in range(_NB - 1):
                for m in range(_NM):
                    i, j = _idx(a, b, m), _idx(a - 1, b + 1, m)
                    if a <= 2:
                        shift = zero + (-L if a == 1 else 0.0) - lock * b
                        mult = min(a, 2) if b == 0 else 1
                        F.append((i, j, shift, mult * t2))
                        F.append((i, j, shift - d.gap_B_meV, mult * w_sp))
                    else:
                        base = zero - d.V_AB_meV * (1 - b) - d.U_BB_meV * b
                        F.append((i, j, 0.81 * d.U_A_meV + base, 2 * t2))
                        F.append((i, j, d.dgap_meV + 0.62 * d.U_A_meV + base, t2p))
        for a in range(2):
            for b in range(1, _NB):
                for m in range(_NM):
                    shift = zero + (-L if a + 1 == 1 else 0.0) - lock * (b - 1)
                    K.append((_idx(a, b, m), _idx(a + 1, b - 1, m), shift, (b if a == 0 else 1) * t2))
        self.F, self.K = (tuple(np.array(v) for v in zip(*ch)) for ch in (F, K))

    def _hops(self, G, levels):
        stored = [self.d.stored(E) for E in levels]
        for (i, j, shift, w), sign in ((self.F, 1.0), (self.K, -1.0)):
            rate = 0.0
            for E, (shifts, p) in zip(levels, stored):
                rate = rate + self.d.line.rate(sign * (E + shift[:, None] + shifts[None, :])) @ p
            _move(G, i, j, w * rate / len(levels))

    def generator(self, levels, contact, *, hops=True, stray=0.0, escape=True, closed=True):
        """Generator (per ps) with the rates averaged over the levels. closed: the output is closed, its leak is
        counted. escape False: no carrier of A is lost over a barrier (the ideal cycle)."""
        d, G = self.d, np.zeros((_BLOCK, _BLOCK))
        levels = np.atleast_1d(levels)
        if hops:
            self._hops(G, levels)
        if self.line is None:
            det = self.dipole_nm * np.abs(levels) / d.distance_nm
            per = 0.25 * (d.g_ueV * 1e-3) ** 2 * d.line_weight * (d.optical.rate(det) + d.optical.rate(-det))
        else:                           # every line with its own weight and side: line minus cavity is the gain
            det, weight = self.line(levels)
            per = np.sum(0.5 * (d.g_ueV * 1e-3) ** 2 * weight * d.optical.rate(det), axis=1)
        if d.six_index is not None:     # [A] the line is in place only with that number; never more than at level 0
            share = np.array([d.stored(E)[1][d.six_index] for E in levels])
            per = per * np.minimum(share / d.stored(0.0)[1][d.six_index], 1.0)
        feed = float(np.mean(per))
        i = np.flatnonzero(_b > 0)
        _move(G, i, _idx(_a[i], _b[i] - 1, np.minimum(_m[i] + 1, _NM - 1)), _b[i] * feed)
        _move(G, i, _idx(_a[i], _b[i] - 1, _m[i]), _b[i] * self.lost_per_ps)
        i = np.flatnonzero(_m > 0)
        _move(G, i, _idx(_a[i], _b[i], _m[i] - 1), _m[i] * self.kc)
        if contact is not None:
            rin, rout = (np.array(v) for v in contact)
            i = np.flatnonzero(_a < _NA - 1)
            _move(G, i, _idx(_a[i] + 1, _b[i], _m[i]), rin[_a[i]])
            i = np.flatnonzero(_a > 0)
            _move(G, i, _idx(_a[i] - 1, _b[i], _m[i]), rout[_a[i]])
        if escape and self.g.escape_per_ns > 0.0:
            i = np.flatnonzero(_a > 0)
            _move(G, i, _idx(_a[i] - 1, _b[i], _m[i]), _a[i] * self.g.escape_per_ns * 1e-3)
        if escape and d.over_barrier:
            i = np.flatnonzero(_a > 0)
            _move(G, i, _idx(_a[i] - 1, _b[i], _m[i]), np.array(d.over_barrier)[_a[i] - 1])
        if stray > 0.0:
            i = np.flatnonzero(_b < _NB - 1)
            _move(G, i, _idx(_a[i], _b[i] + 1, _m[i]), stray)
        full = np.kron(np.eye(_NE), G)
        if closed and self.kl > 0.0:    # the leaked part of a lost photon also moves to the next block
            i = np.flatnonzero(_m > 0)
            j, rate = _idx(_a[i], _b[i], _m[i] - 1), _m[i] * self.kl
            for e in range(_NE - 1):
                full[e * _BLOCK + j, e * _BLOCK + i] -= rate
                full[(e + 1) * _BLOCK + j, e * _BLOCK + i] += rate
        return full

    def edge(self, E_from, E_to, start_ps, length_ps, n):
        """n levels sampled evenly in time on a voltage edge that started start_ps ago."""
        t = start_ps + (np.arange(n) + 0.5) * length_ps / n
        return E_to + (E_from - E_to) * np.exp(-t / self.g.rc_ps)

    def sliced(self, E_from, E_to, length_ps, contact, *, hops=True, stray=0.0, closed=True):
        """Propagator of a voltage edge, followed in time: the rates are averaged over short slices only."""
        U, t = np.eye(_SIZE), 0.0
        while t < length_ps - 1e-9:
            h = min(_SLICE_PS, length_ps - t)
            levels = self.edge(E_from, E_to, t, h, _SAMPLES)
            U = expm(self.generator(levels, contact, hops=hops, stray=stray, closed=closed) * h) @ U
            t += h
        return U

    def phase(self, E_from, E_to, length_ps, contact, stray=0.0, closed=True):
        """Propagator of a fill, wait or opening: the voltage edge, then the rest at the phase's level."""
        t_e = min(EDGE_RC * self.g.rc_ps, length_ps)
        U = self.sliced(E_from, E_to, t_e, contact, hops=self.early, stray=stray, closed=closed)
        if length_ps > t_e:
            G = self.generator(E_to, contact, hops=self.early, stray=stray, closed=closed)
            U = expm(G * (length_ps - t_e)) @ U
        return U


def _ideal(cyc, hold_ps):
    """State at the end of a step of hold_ps at resonance with the injector loaded."""
    v = np.zeros(_SIZE)
    v[_idx(cyc.d.carriers, 0, 0)] = 1.0
    return expm(cyc.generator(0.0, None, escape=False) * max(hold_ps, 0.0)) @ v


def calibrate_feed(dots: Dots, gate: Gate, T_K, hold_ps, stored_target, line=None):
    """(dots, f, missed): the factor f on g^2 of the one-way feed with which the ideal cycle holds stored_target photons
    at the end of a step of hold_ps, as the exact cavity run does [DR]. The stored number rises with f, has a maximum and
    then falls slowly; f is taken on the rising side. missed = None when the target is reached, else the stored number
    at the returned f: the maximum for a target above it, the number at the lowest f for a target below that one."""
    scaled = lambda f: replace(dots, g_ueV=dots.g_ueV * math.sqrt(f))
    stored = lambda f: float(_ideal(_Cycle(scaled(f), gate, float(T_K), True, line=line), hold_ps) @ _M)

    def bisect(lo, hi):                 # stored(lo) < stored_target <= stored(hi)
        for _ in range(40):
            f = math.sqrt(lo * hi)
            if stored(f) > stored_target:
                hi = f
            else:
                lo = f
        return math.sqrt(lo * hi)

    reached = lambda v: abs(v - stored_target) <= 1e-6 * stored_target
    f = bisect(*_FEED_RANGE)            # this plain bisection is kept where it ends on the rising side
    if reached(stored(f)) and stored(1.001 * f) > stored(f):
        return scaled(f), f, None
    grid, values = np.geomspace(*_FEED_RANGE, 25), []
    for i, f in enumerate(grid):
        values.append(stored(f))
        if values[i] >= stored_target:
            f = bisect(grid[i - 1], f) if i else float(f)
            v = stored(f)
            return scaled(f), f, None if reached(v) else v
    k = int(np.argmax(values))          # golden section around the largest point for the maximum
    lo, hi = math.log(grid[max(k - 1, 0)]), math.log(grid[min(k + 1, len(values) - 1)])
    for _ in range(30):
        a, b = hi - (hi - lo) / _GOLDEN, lo + (hi - lo) / _GOLDEN
        if stored(math.exp(a)) > stored(math.exp(b)):
            hi = b
        else:
            lo = a
    f = math.exp(0.5 * (lo + hi))
    v = stored(f)
    if v >= stored_target:              # the peak between two grid points reaches it after all
        f = bisect(grid[max(k - 1, 0)], f)
        return scaled(f), f, None
    return scaled(f), f, v


def run(dots: Dots, gate: Gate, T_K, step_ps, open_ps, *, early_hops=True, perfect_loading=False, open_gain=OPEN_GAIN,
        dipole_nm=FIELD_SHIFT_NM, line=None, removal_ps=0.0, photons_only=False, removal_gain=0.0, step_gain=0.0) -> GateResult:
    """The periodic cycle: fill, wait, step (step_ps long, its voltage edge included) and the open output (open_ps).
    The ideal cycle it is compared with has a step of step_ps - EDGE_RC x rc_ps at resonance, the drive's own step.

    early_hops False: no hop outside the step. perfect_loading True: A starts each step with its carriers, without any
    exchange with its reservoir (both for checks of the limits).

    open_gain: level while the output is open. dipole_nm: dipole length of the line of B. line(levels) -> (detunings,
    weights), each of shape (levels, lines), replaces the single line of the dipole and dots.line_weight. removal_ps:
    after the opening the level goes to removal_gain (0: back to the step) with the output closed, and the next fill
    starts from there; of its light only what leaks through the closed output is counted. photons_only: g2 counts the photons that left early and those in the cavity at the opening, without
    the carriers left in B (their line is off and they do not emit). step_gain: level of the step, target of its voltage
    edge and start of the opening edge (not 0: the levels of the dots do not line up); the ideal cycle stays at 0.
    """
    for name, value in (("fill_ps", gate.fill_ps), ("rc_ps", gate.rc_ps), ("step_ps", step_ps),
                        ("fill_contact_ps", gate.fill_contact_ps)):
        if not value > 0.0:
            raise ValueError(f"{name} must be > 0, got {value}")
    cyc = _Cycle(dots, gate, float(T_K), early_hops, open_gain, dipole_nm, line)
    n = dots.carriers
    E_fill, E_wait = gate.fill_gain_meV, gate.wait_gain_meV
    if perfect_loading:
        cyc.fill_con = cyc.wait_con = cyc.step_con = cyc.open_con = None
    stray = STRAY_PER_ESCAPE * gate.escape_per_ns * 1e-3

    U_fill = cyc.phase(removal_gain if removal_ps > 0.0 else open_gain, E_fill, gate.fill_ps, cyc.fill_con, stray)
    U_wait = cyc.phase(E_fill, E_wait, gate.wait_ps, cyc.wait_con) if gate.wait_ps > 0.0 else np.eye(_SIZE)
    U_step = cyc.sliced(E_wait if gate.wait_ps > 0.0 else E_fill, step_gain, step_ps, cyc.step_con)
    U_open = (cyc.phase(step_gain, open_gain, open_ps, cyc.open_con, closed=False) if open_ps > 0.0
              else np.eye(_SIZE))

    reset = np.zeros((_SIZE, _SIZE))        # the light has left, its count starts again; A and B keep their carriers
    keep = (np.full(_SIZE, n), 0) if perfect_loading else (_A, _B)      # perfect loading: nothing is carried over
    reset[_idx(*keep, 0), np.arange(_SIZE)] = 1.0
    T_map = reset @ U_open @ U_step @ U_wait @ U_fill
    if removal_ps > 0.0:
        T_map = cyc.phase(open_gain, removal_gain, removal_ps, cyc.step_con) @ T_map
    if perfect_loading:
        start = np.zeros(_SIZE)
        start[_idx(n, 0, 0)] = 1.0
        at_step = start
    else:
        values, vectors = np.linalg.eig(T_map)
        start = np.real(vectors[:, int(np.argmin(np.abs(values - 1.0)))])
        start = np.clip(start / start.sum(), 0.0, None)
        start /= start.sum()
        at_step = U_wait @ U_fill @ start
    at_open = U_step @ at_step
    eta = 1.0 if dots.out_ueV is None else dots.out_ueV / (dots.out_ueV + dots.loss_ueV)
    light = float(at_open @ _E) + eta * float(at_open @ _M)        # leaked since the last opening, and the photon
    early = float((at_step - start) @ _E) / light if light > 0.0 else 0.0
    removed = float(start @ _E) / light if light > 0.0 else 0.0

    # the ideal gate has no edge, so its step is the drive's own: the real one is longer by the edge
    ideal = _ideal(cyc, step_ps - EDGE_RC * gate.rc_ps)
    stored, stored_ideal = float(at_open @ _M), float(ideal @ _M)

    K = np.minimum(_E + _M if photons_only else _E + _M + _B, 2)
    p1, p2 = float(at_open[K == 1].sum()), float(at_open[K == 2].sum())
    mean = p1 + 2.0 * p2
    return GateResult(
        ratio=stored / stored_ideal if stored_ideal > 0.0 else float("nan"),
        g2=2.0 * p2 / mean**2 if mean > 0.0 else float("nan"),
        loading=float(at_step[_A == n].sum()), stored=stored, stored_ideal=stored_ideal,
        at_step=tuple(float(v) for v in at_step), at_open=tuple(float(v) for v in at_open), early=max(early, 0.0),
        removal=max(removed, 0.0),
        tilt_share=-math.expm1(-(max(gate.wait_ps, 0.0) * cyc.wait_tilt + step_ps * cyc.step_tilt)),
        tilt_wait_ps=1.0 / cyc.wait_tilt if cyc.wait_tilt > 0.0 else math.inf)
