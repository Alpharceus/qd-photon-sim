"""One-way source in which the optical dot keeps its electrons and receives exactly one hole per clock cycle.

This is a calculation for a device nobody has made. A dot B keeps six electrons (full s and p shell) or two (full s
shell) through an always-on tunnel contact. A second dot A, the injector, hands it one hole. The s hole recombines with
an s electron into a cavity whose output is closed; a new s electron arrives within a few ps, so the photon cannot be
absorbed again; then the clock opens the output
(HoleStep.hold_ps < 0: the opening starts while the hole still hops). fsim_core.oneway_source describes the opposite case (six holes kept,
one electron per cycle). The contact, relaxation and hop times are assumptions.

Not included: exchange fine structure of the open shells beyond the line list, a second hole's own light, spin
memory, and more than two d electrons (for two stored electrons more than two p electrons). The step (run, best, overlap)
also leaves out dots without an s electron and, with six stored, with fewer than two p electrons; real_release holds
them all, because the open level of the gate takes electrons out of the dot.

States [DR]: (place of the hole, n_s, n_p, n_d). Places: "A" (still in the injector), "s" (s shell of B), "x" (excited
shell of B), "g" (gone, photon in the cavity). One coherence rho_sg between "s" with the target configuration c0 and
"g" with c0 minus one s electron is kept exactly; every other optical line is a golden-rule rate.

Units: meV, ps, K, nm inside; couplings and widths named ueV are in ueV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import erfcx

from fsim_core import injector_reservoir as ir
from fsim_core import oneway_cavity as ow
from fsim_core import oneway_source as os1
from fsim_core import swept_cavity as sc
from fsim_core.disk_levels import ShellFactors

HBAR = 0.6582119569                          # meV ps
KB = 0.08617333262                           # meV / K
_COULOMB = 1439.96448 / 12.5                 # e^2 / (4 pi eps0 eps_r) [meV nm]

_PREP_PS = 400.0                             # ps, preparation with the hole in the injector
_R_TAIL_PS = 200.0                           # ps, light counted after the opening ramp
_HOLD_MIN_PS = -100.0                        # ps, the earliest start of the opening before the end of the step
_SUB_PS = 1.0                                # ps, longest sub-step while the coupling changes inside the step [A]
_A, _S, _X, _G = 0, 1, 2, 3                  # places of the hole
# Coulomb pair factors of the shells, averaged over shell and spin (direct minus half the exchange) [DR]
_PAIR = {4: (19 / 32 - 3 / 64, 77 / 128 - 23 / 256, 0.5712890625 - 0.1025390625 / 3),    # sd, pd, dd
         6: (9 / 16, 33 / 64, 163 / 320)}
_SS, _SP, _PP = 1.0, 5 / 8, 5 / 8
_ONE_S = (0.5, 2.0)     # [DR] weights (emission, absorption) of a line whose dot has one s electron before the light: that
#                         electron has the spin the hole needs half of the time; without s electrons either spin pair can form


def _finite(name, value):
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite, got {value}")


def _positive(name, value):
    _finite(name, value)
    if np.any(np.asarray(value) <= 0):
        raise ValueError(f"{name} must be > 0, got {value}")


def _nonneg(name, value):
    _finite(name, value)
    if np.any(np.asarray(value) < 0):
        raise ValueError(f"{name} must be >= 0, got {value}")


def _one_of(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


# ------------------------------------------------------------------ inputs

@dataclass(frozen=True)
class StoredDot:
    """The emitting dot: electrons kept, electron and hole shell gaps, s-shell Coulomb energies."""
    stored: int
    D_e_meV: float
    D_e2_meV: float
    D_h_meV: float
    D_h2_meV: float
    U_ee_meV: float
    U_eh_meV: float
    U_hh_meV: float
    d_places: int = 4
    hole_levels_meV: tuple = ()         # gaps of all higher hole levels, once per Kramers pair (empty: p and d shells)
    factors: ShellFactors | None = None     # calculated shell factors; None = the oscillator values (_PAIR, _attraction_B)

    def __post_init__(self):
        _one_of("stored", self.stored, (2, 6))
        _one_of("d_places", self.d_places, (4, 6))
        if self.factors is not None:
            if not isinstance(self.factors, ShellFactors):
                raise ValueError(f"factors must be a ShellFactors or None, got {type(self.factors).__name__}")
            _one_of("d_places with factors", self.d_places, (4,))     # no factors are calculated for the 2s level
        for name in ("D_e_meV", "D_e2_meV", "D_h_meV", "D_h2_meV", "U_ee_meV", "U_eh_meV", "U_hh_meV"):
            _positive(name, getattr(self, name))
        for gap in self.hole_levels_meV:
            _positive("hole_levels_meV", gap)


@dataclass(frozen=True)
class ElectronContact:
    """Always-on electron contact and relaxation; all times are [A]."""
    fermi_offset_meV: float
    s_ps: float = 5.0
    p_ps: float = 5.0
    d_ps: float = 5.0
    relax_ps: float = 4.0
    relax_d_ps: float = 2.0
    hole_relax_ps: float = 1.0
    leak_per_ns: float = 0.0            # electrons that leave a full p shell of B per ns (0: none)

    def __post_init__(self):
        _finite("fermi_offset_meV", self.fermi_offset_meV)
        _nonneg("leak_per_ns", self.leak_per_ns)
        for name in ("s_ps", "p_ps", "d_ps", "relax_ps", "relax_d_ps", "hole_relax_ps"):
            _positive(name, getattr(self, name))


@dataclass(frozen=True)
class HoleStep:
    """The hop of the hole from the injector; attraction_meV is (V_s, V_p, V_d) of a hole in A.

    hold_ps is the pause between the end of the step and the start of the opening ramp. Negative: the ramp starts that
    long before the step ends, while the hop is still on."""
    hop_ps: float = 5.0
    width_meV: float = 0.2
    holes: int = 1
    attraction_meV: tuple = (12.0, 11.0, 10.0)
    hold_ps: float = 15.0
    removal_ps: float = 100.0

    def __post_init__(self):
        _positive("hop_ps", self.hop_ps)
        _positive("width_meV", self.width_meV)
        _one_of("holes", self.holes, (1, 2))
        if len(self.attraction_meV) != 3:
            raise ValueError(f"attraction_meV must be three numbers, got {self.attraction_meV}")
        _nonneg("attraction_meV", self.attraction_meV)
        _finite("hold_ps", self.hold_ps)
        if self.hold_ps < _HOLD_MIN_PS:
            raise ValueError(f"hold_ps must be >= {_HOLD_MIN_PS:g}, got {self.hold_ps}")
        _nonneg("removal_ps", self.removal_ps)


@dataclass(frozen=True)
class Storage:
    """Cavity and losses; auger_ps = 0 means no Auger loss. detuning_meV is the target line minus the cavity."""
    g_ueV: float
    linewidth_ueV: float
    kappa_out_ueV: float
    kappa_int_ueV: float = 1.0
    leak_ueV: float = 0.2
    open_rise_ps: float = 50.0
    lifetime_ns: float = 1.7
    auger_ps: float = 0.0
    phonon_factor: float = 1.0
    detuning_meV: float = 0.0

    def __post_init__(self):
        for name in ("g_ueV", "kappa_out_ueV", "lifetime_ns", "phonon_factor"):
            _positive(name, getattr(self, name))
        for name in ("linewidth_ueV", "kappa_int_ueV", "leak_ueV", "open_rise_ps", "auger_ps"):
            _nonneg(name, getattr(self, name))
        _finite("detuning_meV", self.detuning_meV)


@dataclass(frozen=True)
class StepResult:
    step_ps: float
    photons: float
    stored: float
    hole_left: float
    in_injector: float
    left_after_removal: float
    photon_ps: float                    # time integral of P_g over the step
    hole_ps: float                      # time integral of P_s + P_x over the step
    p_target: float                     # chance of c0 at the start
    fermi_offset_meV: float
    window_meV: float                   # mu(next electron) - mu
    window_hole_meV: float              # the same with the next electron added beside an s hole
    t_ps: np.ndarray
    p_injector: np.ndarray
    p_hole: np.ndarray
    p_photon: np.ndarray
    left_ps: float = 0.0                # time integral of the light already out (negative hold_ps only)


# ------------------------------------------------------------------ energies and rates

def _attraction_B(dot):
    """(a_s, a_p, a_d, a_d+-) of a hole in B [meV]."""
    if dot.factors is not None:
        a_d = dot.factors.hole_d * dot.U_eh_meV
        return dot.U_eh_meV, dot.factors.hole_p * dot.U_eh_meV, a_d, a_d
    q = dot.U_ee_meV**-2 / (dot.U_ee_meV**-2 + dot.U_hh_meV**-2)
    a_d = dot.U_eh_meV * (1 - q + 3 * q**2 / 8)
    a_2s = dot.U_eh_meV * (1 - q + 3 * q**2 / 4)
    mean = a_d if dot.d_places == 4 else (2 * a_d + a_2s) / 3
    return dot.U_eh_meV, dot.U_eh_meV * (1 - q / 2), mean, a_d


def _energy(dot, step, c, place):
    ns, np_, nd = c
    sd, pd, dd = _PAIR[dot.d_places]
    s_p, p_p = _SP, _PP
    f = dot.factors
    if f is not None:
        s_p, p_p, sd, pd, dd = f.sp, f.pp, f.sd, f.pd, f.dd
    ee = (_SS * ns * (ns - 1) / 2 + s_p * ns * np_ + p_p * np_ * (np_ - 1) / 2
          + sd * ns * nd + pd * np_ * nd + dd * nd * (nd - 1) / 2)
    e = np_ * dot.D_e_meV + nd * (dot.D_e_meV + dot.D_e2_meV) + dot.U_ee_meV * ee
    if place == _G:
        return e
    a = step.attraction_meV if place == _A else _attraction_B(dot)[:3]
    return e - ns * a[0] - np_ * a[1] - nd * a[2]


class _Model:
    """Configurations and the classical rates of one dot, contact and hop; `matrix` adds light and coherence."""

    def __init__(self, dot, contact, step, storage, T_K, all_states=False):
        """all_states: every number of s electrons (0 to 2) and, with six stored, of p electrons (0 to 4)."""
        for name, value, cls in (("dot", dot, StoredDot), ("contact", contact, ElectronContact),
                                 ("step", step, HoleStep), ("storage", storage, Storage)):
            if not isinstance(value, cls):
                raise ValueError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
        _positive("T_K", T_K)
        self.dot, self.step, self.storage = dot, step, storage
        kT = KB * T_K
        six = dot.stored == 6
        self.places = (2, 4, dot.d_places)
        s_shell = (0, 1, 2) if all_states else (1, 2)
        p_shell = (0, 1, 2) if not six else (0, 1, 2, 3, 4) if all_states else (2, 3, 4)
        self.configs = list(product(s_shell, p_shell, (0, 1, 2) if six else (0,)))
        self.index = {c: i for i, c in enumerate(self.configs)}
        self.c0 = (2, 4, 0) if six else (2, 0, 0)
        last = (2, 3, 0) if six else (1, 0, 0)
        nxt = (2, 4, 1) if six else (2, 1, 0)
        mu = _energy(dot, step, self.c0, _G) - _energy(dot, step, last, _G)
        self.window = _energy(dot, step, nxt, _G) - _energy(dot, step, self.c0, _G) - mu
        self.window_hole = _energy(dot, step, nxt, _S) - _energy(dot, step, self.c0, _S) - mu
        ef = mu + contact.fermi_offset_meV
        nc = self.nc = len(self.configs)

        times = (contact.s_ps, contact.p_ps, contact.d_ps)
        mult = lambda c: comb(2, c[0]) * comb(4, c[1]) * comb(dot.d_places, c[2])
        W = np.zeros((4 * nc, 4 * nc))              # W[to, from]
        for place in (_A, _S, _X, _G):
            E = [_energy(dot, step, c, place) for c in self.configs]
            base = place * nc
            for i, c in enumerate(self.configs):
                for k in range(3):                  # contact: c <-> c + one electron in shell k
                    u = tuple(n + (j == k) for j, n in enumerate(c))
                    j = self.index.get(u)
                    if j is None:
                        continue
                    x = (E[j] - E[i] - ef) / kT
                    f = 0.5 * (1.0 - math.tanh(0.5 * x))
                    W[base + j, base + i] += (self.places[k] - c[k]) / times[k] * f
                    W[base + i, base + j] += (c[k] + 1) / times[k] * (1.0 - f)
                ns, np_, nd = c                     # relaxation: c is the upper configuration
                if contact.leak_per_ns > 0.0:       # [DR] a p electron leaves B; left out at the edge of the states
                    j = self.index.get((ns, np_ - 1, nd))
                    if j is not None:
                        W[base + j, base + i] += contact.leak_per_ns * 1e-3 * np_ / 4
                downs = []
                if np_ > 0 and ns < 2:
                    downs.append(((ns + 1, np_ - 1, nd), np_ / 4 * (2 - ns) / contact.relax_ps))
                if nd > 0 and np_ < 4:
                    downs.append(((ns, np_ + 1, nd - 1), nd / dot.d_places * (4 - np_) / contact.relax_d_ps))
                for v, rate in downs:
                    j = self.index.get(v)
                    if j is None:
                        continue
                    W[base + j, base + i] += rate
                    W[base + i, base + j] += rate * mult(c) / mult(v) * math.exp(-(E[i] - E[j]) / kT)
        if dot.hole_levels_meV:                 # the exact sum over the levels, each one Kramers pair like the ground
            up = sum(math.exp(-gap / kT) for gap in dot.hole_levels_meV) / contact.hole_relax_ps
        else:
            up = (2 * math.exp(-dot.D_h_meV / kT) + 3 * math.exp(-(dot.D_h_meV + dot.D_h2_meV) / kT)) / contact.hole_relax_ps
        for i in range(nc):
            W[_X * nc + i, _S * nc + i] += up
            W[_S * nc + i, _X * nc + i] += 1.0 / contact.hole_relax_ps
        self.W = W

        de0 = _energy(dot, step, self.c0, _S) - _energy(dot, step, self.c0, _A)
        H = np.zeros_like(W)
        self.hop_cost = np.zeros(nc)                 # meV that the hop costs more than with the target configuration
        for i, c in enumerate(self.configs):
            de = _energy(dot, step, c, _S) - _energy(dot, step, c, _A) - de0
            self.hop_cost[i] = de
            rate = 1.0 / (1.0 + (2.0 * de / step.width_meV) ** 2) / step.hop_ps
            H[_S * nc + i, _A * nc + i] = rate
            H[_A * nc + i, _S * nc + i] = rate * (0.5 if step.holes == 2 else 1.0)
        self.H = H

        decay = 1.0 / (1000.0 * storage.lifetime_ns) + (1.0 / storage.auger_ps if storage.auger_ps > 0 else 0.0)
        self.decay = np.zeros(4 * nc)
        self.decay[_S * nc:_G * nc] = decay

        # optical lines: (s state, g state, detunings [meV], weights, factors of emission and absorption) of every c
        # with an s electron other than c0; with n_s = 1 only among all_states
        a_s, a_p, _, a_d = _attraction_B(dot)
        U, n0 = dot.U_ee_meV, self.c0[1]
        f = dot.factors
        sp_d, sp_x, sd_d, sd_x = ((0.75, 0.25, 19 / 32, 3 / 32) if f is None else
                                  (f.sp_direct, f.sp_exchange, f.sd_direct, f.sd_exchange))
        self.lines = []
        for i, c in enumerate(self.configs):
            ns, np_, nd = c
            if c == self.c0 or ns == 0 or (ns == 1 and not all_states):
                continue
            alone = a_s - U if ns == 1 else 0.0      # [DR] one s electron less: its attraction and its repulsion are gone
            delta, prob = [], []
            for kp, kd in product(range(3), range(3)):
                p = comb(2, kp) * comb(2, np_ - kp) / comb(4, np_) if kp <= np_ else 0.0
                q = comb(2, kd) * comb(2, nd - kd) / comb(4, nd) if kd <= nd else 0.0
                if p * q > 0:
                    delta.append((np_ - n0) * (sp_d * U - a_p) - sp_x * U * (kp - n0 / 2)
                                 + nd * (sd_d * U - a_d) - sd_x * U * kd + alone)
                    prob.append(p * q)
            self.lines.append((_S * nc + i, _G * nc + self.index[(ns - 1, np_, nd)], np.array(delta), np.array(prob),
                               _ONE_S if ns == 1 else (1.0, 1.0)))
        self.s0 = _S * nc + self.index[self.c0]
        self.g0 = _G * nc + self.index[(1, n0, 0)]
        self.G = storage.g_ueV * 1e-3 / math.sqrt(2.0) * math.sqrt(storage.phonon_factor)
        self.n = 4 * nc + 2                          # the last two are Re and Im of rho_sg

    def matrix(self, kappa_ueV, hop, shift_meV=0.0, lines=True):
        """(generator, exit rates of the classical states, {g state: reabsorption rate}) at output coupling kappa.

        shift_meV moves the target line further from the cavity than storage.detuning_meV; the detuning moves every line.
        """
        st, nc = self.storage, self.nc
        kap = (kappa_ueV + st.kappa_int_ueV) * 1e-3 / HBAR
        W = self.W + self.H if hop else self.W
        exits = W.sum(axis=0) + self.decay           # without the output and without the light
        L = np.zeros((self.n, self.n))
        m = 4 * nc
        L[:m, :m] = W
        diag = exits.copy()
        diag[_G * nc:] += kap
        L[np.arange(m), np.arange(m)] -= diag

        def gamma(s, g):
            return 0.5e-3 * st.linewidth_ueV + 0.5 * HBAR * (exits[s] + exits[g] + kap)

        back = {}
        if lines:
            for s, g, delta, prob, (up, down) in self.lines:
                gam = gamma(s, g)
                d = delta + st.detuning_meV
                r = float(prob @ (2.0 * self.G**2 * gam / ((d**2 + gam**2) * HBAR)))
                L[g, s] += r * up
                L[s, s] -= r * up
                L[s, g] += r * down
                L[g, g] -= r * down
                back[g] = r * down
        s, g, re, im = self.s0, self.g0, m, m + 1
        G, gam, D = self.G / HBAR, gamma(s, g) / HBAR, (shift_meV + st.detuning_meV) / HBAR
        L[s, im] -= 2.0 * G
        L[g, im] += 2.0 * G
        L[im, s] += G
        L[im, g] -= G
        L[re, re] = L[im, im] = -gam
        L[re, im] = D
        L[im, re] = -D
        return L, exits, back

    def start(self):
        """State after the preparation: the hole in the injector, contact and relaxation on, output closed."""
        p = np.zeros(self.n)
        p[_A * self.nc + self.index[self.c0]] = 1.0
        return expm(self.matrix(self.storage.leak_ueV, False)[0] * _PREP_PS) @ p

    def total(self, p, place):
        return p[..., place * self.nc:(place + 1) * self.nc].sum(axis=-1)


def fewer_electrons(dot, step, T_K, fermi_offset_meV) -> float:
    """Thermal share of dots with fewer electrons than the states of _Model hold, at a Fermi offset of the contact [DR].

    All shell numbers (s 0..2, p 0..4, d 0..2) of the dot without a hole, weighted as the contact fills them. _Model
    carries at least one s electron, and with six stored also at least two p electrons."""
    for name, value, cls in (("dot", dot, StoredDot), ("step", step, HoleStep)):
        if not isinstance(value, cls):
            raise ValueError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    _positive("T_K", T_K)
    _finite("fermi_offset_meV", fermi_offset_meV)
    six = dot.stored == 6
    c0, last = ((2, 4, 0), (2, 3, 0)) if six else ((2, 0, 0), (1, 0, 0))
    ef = _energy(dot, step, c0, _G) - _energy(dot, step, last, _G) + fermi_offset_meV
    configs = list(product(range(3), range(5), range(dot.d_places + 1 if six else 3)))
    logs = np.array([math.log(comb(2, s) * comb(4, p) * comb(dot.d_places, d))
                     - (_energy(dot, step, (s, p, d), _G) - ef * (s + p + d)) / (KB * T_K) for s, p, d in configs])
    w = np.exp(logs - logs.max())
    below = np.array([s < 1 or p < (2 if six else 0) for s, p, _ in configs])
    return float(w[below].sum() / w.sum())


# ------------------------------------------------------------------ the step

def _collected(storage, hold_ps):
    """Share of a photon stored at the end of the step that still leaves during the opening ramp and 200 ps after it.

    hold_ps >= 0: after the hold. hold_ps < 0: the ramp has run for -hold_ps at the end of the step [DR]."""
    ki, k0, k1 = (v * 1e-3 / HBAR for v in (storage.kappa_int_ueV, storage.leak_ueV, storage.kappa_out_ueV))
    rise = storage.open_rise_ps
    ran = max(-hold_ps, 0.0)                    # part of the ramp already past
    R, done = 0.0, 0.0
    if rise > ran:
        x, w = np.polynomial.legendre.leggauss(64)
        t = ran + 0.5 * (rise - ran) * (x + 1.0)
        k = k0 + (k1 - k0) * t / rise
        R = float(0.5 * (rise - ran) * w @ (k * np.exp(-((k0 + ki) * (t - ran)
                                                         + (k1 - k0) * (t**2 - ran**2) / (2.0 * rise)))))
        done = (0.5 * ((k0 + (k1 - k0) * ran / rise) + k1) + ki) * (rise - ran)
    tail = _R_TAIL_PS - max(ran - rise, 0.0)    # the window ends 200 ps after the ramp, as in overlap
    R += math.exp(-done) * k1 / (k1 + ki) * -math.expm1(-(k1 + ki) * tail)
    return math.exp(-(k0 + ki) * max(hold_ps, 0.0)) * R


def _step_fits(step_ps, step):
    if step_ps + step.hold_ps < 0:
        raise ValueError(f"step_ps must be at least -hold_ps = {-step.hold_ps:g} ps, got {step_ps}")


# ------------------------------------------------------------------ opening inside the step (hold_ps < 0)

def _expmv(M, y, h, norm):
    """expm(M h) @ y by a scaled Taylor series; cheaper than a matrix exponential for one vector.

    norm is the 1-norm of the block of M without the integral rows, which only add up what that block does.
    """
    parts = max(1, math.ceil(h * norm / 5.0))
    small = 1e-14 * np.abs(y).max()
    for _ in range(parts):
        term = y
        for j in range(1, 60):
            term = M @ term
            term *= h / (parts * j)
            y = y + term
            if j > 5 and j % 3 == 0 and np.abs(term).max() <= small:
                break
    return y


class _Opening:
    """The step after the output has started to open; tau is the time since then, the hop stays on.

    The state has four extra rows: the integrals of P_g and P_s + P_x, the light that has left through the output and
    the time integral of that light.
    """

    def __init__(self, model):
        self.model, self.size, self.matrices, self.full, self.norms = model, model.n + 4, {}, {}, {}

    def matrix(self, kappa_ueV):
        if kappa_ueV not in self.matrices:
            n, nc = self.model.n, self.model.nc
            M = np.zeros((self.size, self.size))
            M[:n, :n] = self.model.matrix(kappa_ueV, True)[0]
            M[n, _G * nc:4 * nc] = 1.0
            M[n + 1, _S * nc:_G * nc] = 1.0
            M[n + 2, _G * nc:4 * nc] = kappa_ueV * 1e-3 / HBAR
            M[n + 3, n + 2] = 1.0
            self.matrices[kappa_ueV] = M
            self.norms[kappa_ueV] = float(np.abs(M[:n, :n]).sum(axis=0).max())
        return self.matrices[kappa_ueV]

    def pieces(self, a, b):
        """(kappa [ueV], length) of the sub-steps from tau = a to b, the coupling taken at the middle of each."""
        st = self.model.storage
        rise = st.open_rise_ps
        cuts = [a, rise, b] if a < rise < b else [a, b]
        for u, v in zip(cuts, cuts[1:]):
            m = math.ceil((v - u) / _SUB_PS - 1e-9)
            for j in range(m):
                h = (v - u) / m
                frac = min((u + (j + 0.5) * h) / rise, 1.0) if rise > 0 else 1.0
                yield st.leak_ueV + (st.kappa_out_ueV - st.leak_ueV) * frac, h

    def forward(self, y, a, b):
        for kappa, h in self.pieces(a, b):
            if kappa == self.model.storage.kappa_out_ueV:       # open: the same matrix again and again
                if (kappa, h) not in self.full:
                    self.full[kappa, h] = expm(self.matrix(kappa) * h)
                y = self.full[kappa, h] @ y
            else:
                y = _expmv(self.matrix(kappa), y, h, self.norms[kappa])
        return y

    def backward(self, w, duration):
        """w @ (propagator from tau = 0 to duration)."""
        for kappa, h in reversed(list(self.pieces(0.0, duration))):
            if kappa == self.model.storage.kappa_out_ueV:
                if (kappa, h) not in self.full:
                    self.full[kappa, h] = expm(self.matrix(kappa) * h)
                w = w @ self.full[kappa, h]
            else:
                M = self.matrix(kappa)
                w = _expmv(M.T, w, h, self.norms[kappa])
        return w


def _before(model, p0):
    """(generator, 1 ps propagator, state) before the opening, with the two integral rows of run."""
    n, nc = model.n, model.nc
    A = np.zeros((n + 2, n + 2))
    A[:n, :n] = model.matrix(model.storage.leak_ueV, True)[0]
    A[n, _G * nc:4 * nc] = 1.0
    A[n + 1, _S * nc:_G * nc] = 1.0
    y = np.zeros(n + 2)
    y[:n] = p0
    return A, expm(A), y


def _choose(model, p0, hold_ps, max_ps):
    """(step_ps, photons) of the whole number of ps with the most light, for hold_ps < 0.

    All candidates at once: they share the path up to the opening and the ramp after it, so the light of each is one
    functional, carried backwards through the ramp, applied to the state at its own opening time.
    """
    n, nc = model.n, model.nc
    d = -hold_ps
    lo, last = math.ceil(d), int(max_ps)
    if last < lo:
        raise ValueError(f"max_ps must be at least -hold_ps = {d:g} ps, got {max_ps}")
    A, U, x = _before(model, p0)
    w = np.zeros(n + 4)
    w[n + 2] = 1.0
    w[_G * nc:4 * nc] = _collected(model.storage, hold_ps)
    w = _Opening(model).backward(w, d)[:n + 2]
    if lo > d:
        x = expm(A * (lo - d)) @ x
    light = np.zeros(last - lo + 1)
    for i in range(light.size):
        light[i] = w @ x
        x = U @ x
    i = int(np.argmax(light))
    return float(lo + i), float(light[i])


def _early(model, p0, hold_ps, step_ps):
    """(states at the whole ps up to step_ps, state at its end) with the opening starting inside the step."""
    d = -hold_ps                                # ramp time run when the step ends
    opening = _Opening(model)
    A, U, y = _before(model, p0)
    start = step_ps + hold_ps                   # the opening
    path = [y]
    for _ in range(int(math.floor(start))):
        path.append(U @ path[-1])
    y = path[-1]
    if start > len(path) - 1:
        y = expm(A * (start - (len(path) - 1))) @ y
    y = np.concatenate([y, [0.0, 0.0]])
    tau = 0.0
    for i in range(len(path), int(math.floor(step_ps)) + 1):
        y, tau = opening.forward(y, tau, i - start), i - start
        path.append(y[:model.n + 2])
    return np.array(path), opening.forward(y, tau, d)


def run(dot, contact, step, storage, T_K, step_ps=None, max_ps=300) -> StepResult:
    """One clock cycle. step_ps = None: the whole number of ps up to max_ps with the most photons (for hold_ps >= 0
    these are at the step with the largest P_g; for hold_ps < 0 the light out during the step counts as well)."""
    if step_ps is not None:
        _positive("step_ps", step_ps)
    _positive("max_ps", max_ps)
    if step_ps is None and max_ps < 1:
        raise ValueError(f"max_ps must be at least 1, got {max_ps}")
    model = _Model(dot, contact, step, storage, T_K)
    if step_ps is not None:
        _step_fits(step_ps, step)
    n, nc = model.n, model.nc
    p0 = model.start()

    share = _collected(storage, step.hold_ps)
    early, left = 0.0, 0.0                      # light out during the step and its time integral
    if step.hold_ps < 0:
        if step_ps is None:
            step_ps = _choose(model, p0, step.hold_ps, max_ps)[0]
        path, end = _early(model, p0, step.hold_ps, step_ps)
        early, left = float(end[n + 2]), float(end[n + 3])
    else:
        # two extra rows integrate P_g and P_s + P_x
        A = np.zeros((n + 2, n + 2))
        A[:n, :n] = model.matrix(storage.leak_ueV, True)[0]
        A[n, _G * nc:4 * nc] = 1.0
        A[n + 1, _S * nc:_G * nc] = 1.0
        U = expm(A)
        last = int(max_ps) if step_ps is None else int(math.floor(step_ps))
        path = np.zeros((last + 1, n + 2))
        path[0, :n] = p0
        for i in range(last):
            path[i + 1] = U @ path[i]
        if step_ps is None:
            i = int(np.argmax(model.total(path, _G)))
            step_ps, path = float(i), path[:i + 1]
        end = path[-1]
        rest = step_ps - (len(path) - 1)
        if rest > 0:
            end = expm(A * rest) @ end
    stored = float(model.total(end, _G))

    p = end[:n].copy()
    p[_A * nc:_S * nc] = 0.0
    p[_G * nc:] = 0.0                           # "g" and the coherence
    p = expm(model.matrix(storage.kappa_out_ueV, False)[0] * step.removal_ps) @ p

    return StepResult(
        step_ps=float(step_ps), photons=early + stored * share, stored=stored,
        hole_left=float(model.total(end, _S) + model.total(end, _X)), in_injector=float(model.total(end, _A)),
        left_after_removal=float(model.total(p, _S) + model.total(p, _X)),
        photon_ps=float(end[n]), hole_ps=float(end[n + 1]), p_target=float(p0[_A * nc + model.index[model.c0]]),
        fermi_offset_meV=float(contact.fermi_offset_meV), window_meV=float(model.window),
        window_hole_meV=float(model.window_hole), t_ps=np.arange(len(path), dtype=float),
        p_injector=model.total(path, _A), p_hole=model.total(path, _S) + model.total(path, _X),
        p_photon=model.total(path, _G), left_ps=left)


def best(dot, contact, step, storage, T_K, step_ps=None, max_ps=300) -> StepResult:
    """run at the Fermi offset (0.15 ... 0.90 of the window, steps of 0.05) with the most photons."""
    window = _Model(dot, contact, step, storage, T_K).window
    contacts = [replace(contact, fermi_offset_meV=float(0.05 * k * window)) for k in range(3, 19)]
    if step.hold_ps < 0 and step_ps is None:    # choose offset and step first, then one full run
        found = []
        for c in contacts:
            model = _Model(dot, c, step, storage, T_K)
            found.append(_choose(model, model.start(), step.hold_ps, max_ps))
        i = max(range(len(found)), key=lambda j: found[j][1])
        return run(dot, contacts[i], step, storage, T_K, found[i][0], max_ps)
    runs = [run(dot, c, step, storage, T_K, step_ps, max_ps) for c in contacts]
    return max(runs, key=lambda r: r.photons)


def overlap(dot, contact, step, storage, T_K, step_ps, dt_ps=1.0, shift_meV=20.0, tail_ps=200.0) -> tuple:
    """(overlap of two photons, light) of everything that leaves, leak included, from the first-order coherence.

    The operator a rho(t_i) has one amplitude O_g per configuration of the "g" states and one, O_x = <g|..|s c0>, for
    the target with the hole still there. With rho_sg = Re + i Im, O_x starts at Re - i Im and the bra-side
    Hamiltonian couples O_x and the target's O_g with +i G / hbar [DR]. This sign reproduces a full density matrix
    (check 10 of the verifier); -i G / hbar with the same start does not. storage.detuning_meV turns O_x against rho_sg
    throughout; shift_meV is added to it after the step.
    """
    _positive("step_ps", step_ps)
    _positive("dt_ps", dt_ps)
    _finite("shift_meV", shift_meV)
    _nonneg("tail_ps", tail_ps)
    model = _Model(dot, contact, step, storage, T_K)
    _step_fits(step_ps, step)
    nc = model.nc
    N = int(round((step_ps + step.hold_ps + storage.open_rise_ps + tail_ps) / dt_ps))
    if N < 1:
        raise ValueError(f"dt_ps must not exceed twice the length of the cycle, got {dt_ps}")
    t = (np.arange(N) + 0.5) * dt_ps
    opening = step_ps + step.hold_ps
    if storage.open_rise_ps > 0:
        frac = np.clip((t - opening) / storage.open_rise_ps, 0.0, 1.0)
    else:
        frac = (t > opening).astype(float)
    kappa = storage.leak_ueV + (storage.kappa_out_ueV - storage.leak_ueV) * frac

    cache = {}

    def half(k, during):
        if (k, during) not in cache:
            shift = 0.0 if during else shift_meV
            L, exits, back = model.matrix(k, during, shift, lines=during)
            kap = (k + storage.kappa_int_ueV) * 1e-3 / HBAR
            O = np.zeros((nc + 1, nc + 1), complex)
            g = slice(_G * nc, 4 * nc)
            O[:nc, :nc] = L[g, g]
            O[np.arange(nc), np.arange(nc)] += 0.5 * kap           # an amplitude loses kappa / 2, not kappa
            for state, r in back.items():
                i = state - _G * nc
                O[i, i] += 0.5 * r                                 # L already holds -r
            i0 = model.g0 - _G * nc
            O[nc, nc] = (-(0.5e-3 * storage.linewidth_ueV / HBAR + 0.5 * (exits[model.s0] + exits[model.g0]))
                         + 1j * (shift + storage.detuning_meV) / HBAR)
            O[nc, i0] = O[i0, nc] = 1j * model.G / HBAR
            cache[k, during] = expm(L * dt_ps / 2.0), expm(O * dt_ps / 2.0)
        return cache[k, during]

    w = kappa * 1e-3 * dt_ps / HBAR
    p = model.start()
    O = np.zeros((nc + 1, N), complex)
    P_g = np.zeros(N)
    pairs = 0.0
    for j in range(N):
        U, V = half(float(kappa[j]), bool(t[j] < step_ps))
        p = U @ (p if j == 0 else prev @ p)
        if j:
            O[:, :j] = V @ (prev_V @ O[:, :j])
            pairs += w[j] * float(w[:j] @ np.abs(O[:nc, :j].sum(axis=0)) ** 2)
        P_g[j] = model.total(p, _G)
        O[:nc, j] = p[_G * nc:4 * nc]
        O[nc, j] = p[4 * nc] - 1j * p[4 * nc + 1]
        prev, prev_V = U, V
    light = float(w @ P_g)
    if not light > 0:
        return float("nan"), light
    return float((2.0 * pairs + np.sum((w * P_g) ** 2)) / light**2), light


# ------------------------------------------------------------------ release with the real gate
# overlap() above puts the line of B far from the cavity after the step, switches the hop and the other lines off and
# never closes the output. A real gate moves the line by 0.5 to 2 meV only, so a hole left in B still makes its photon,
# late, while the output is open. real_release follows the gate through step, opening, closing and removal. overlap()
# stays in use for a perfect gate.

_CONTACT_STEP_MEV = 0.25                     # meV [A: numerical], grid of the gate levels of the electron contact


@lru_cache(maxsize=16)
def phonon_wings(ph, T_K) -> tuple:
    """(eps [meV], A(eps) [1/meV], B2) of a phonon card: its side band and its zero-phonon weight [DR].

    Independent-boson lineshape of swept_cavity on 0 to 40 ps [A: numerical]; B2 = exp(-S) is taken out and the rest is
    Fourier transformed. eps = photon energy minus zero-phonon line, so the emission side band lies at eps < 0; the area
    of A is 1 - B2. ph = None: no side band, B2 = 1.
    """
    _positive("T_K", T_K)
    eps = np.linspace(-25.0, 25.0, 2001)                             # meV [A: numerical]
    if ph is None:
        return eps, np.zeros(eps.size), 1.0
    w, J = sc._card_spectral_density(ph)
    t = np.arange(0.0, 40.0, 0.01)                                   # ps [A: numerical]
    G, shift_ueV, S = sc.lineshape(w, J, T_K, t)
    B2 = math.exp(-float(np.real(S)))
    f = np.exp(-G) * np.exp(-1j * float(shift_ueV) * 1e-3 / HBAR * t) - B2
    f[0] *= 0.5
    A = np.clip(np.array([(np.exp(1j * e * t / HBAR) * f).sum().real for e in eps]) * 0.01 / (math.pi * HBAR), 0.0, None)
    if np.interp(-1.5, eps, A) < np.interp(1.5, eps, A):             # the sign of the transform: emission below the line
        A = A[::-1]
    return eps, A, B2


def _step_matrices(W, decay, photon, s0, g0, lines, G2_meV2, side, linewidth_ueV, kappa_int_ueV, kappa_ueV, D_meV):
    """(generator L of the populations and rho_sg, generator O of the operator a rho) of one instant [DR].

    W[to, from] = classical rates [1/ps] and decay = loss rates of the m states; photon = the states with the photon in
    the cavity, among them g0. s0 -> g0 is the target line, kept coherent with the coupling G2_meV2 (0: no light is
    made). lines = [(s, g, detunings [meV], weights, (emission factor, absorption factor))] are golden-rule lines; the
    factors multiply line and side band. side(d) = rate at which the side band of a
    line d meV above the cavity fills it (None: no side band); side(-d) is the reverse. D_meV = line minus cavity.
    Layout: L has the m states, then Re and Im of rho_sg; O has the photon states, then O_x.
    """
    m = len(decay)
    kap = (kappa_ueV + kappa_int_ueV) * 1e-3 / HBAR
    lw = linewidth_ueV * 1e-3
    exits = W.sum(axis=0) + decay
    L = np.zeros((m + 2, m + 2))
    L[:m, :m] = W
    diag = exits.copy()
    diag[photon] += kap
    L[np.arange(m), np.arange(m)] -= diag

    def half_width(s, g):
        return 0.5 * lw + 0.5 * HBAR * (exits[s] + exits[g] + kap)

    back = np.zeros(m)

    def exchange(s, g, emit, absorb):
        L[g, s] += emit
        L[s, s] -= emit
        L[s, g] += absorb
        L[g, g] -= absorb
        back[g] += absorb

    for s, g, delta, prob, (up, down) in lines:
        gam = half_width(s, g)
        d = delta + D_meV
        r = float(prob @ (2.0 * G2_meV2 * gam / ((d**2 + gam**2) * HBAR)))
        emit, absorb = r, r
        if side is not None:
            emit, absorb = r + float(prob @ side(d)), r + float(prob @ side(-d))
        exchange(s, g, emit * up, absorb * down)
    emit, absorb = (0.0, 0.0) if side is None else (float(side(D_meV)), float(side(-D_meV)))
    exchange(s0, g0, emit, absorb)
    re, im = m, m + 1
    G, D = math.sqrt(G2_meV2) / HBAR, D_meV / HBAR
    gam = half_width(s0, g0) / HBAR + 0.5 * (emit + absorb)
    L[s0, im] -= 2.0 * G
    L[g0, im] += 2.0 * G
    L[im, s0] += G
    L[im, g0] -= G
    L[re, re] = L[im, im] = -gam
    L[re, im] = D
    L[im, re] = -D

    n = len(photon)
    x = list(photon).index(g0)
    O = np.zeros((n + 1, n + 1), complex)
    O[:n, :n] = L[np.ix_(photon, photon)]
    O[np.arange(n), np.arange(n)] += 0.5 * kap + 0.5 * back[photon]     # an amplitude loses kappa / 2, not kappa
    O[n, n] = -(0.5 * lw / HBAR + 0.5 * (exits[s0] + exits[g0]) + 0.5 * emit) + 1j * D
    O[n, x] = O[x, n] = 1j * G
    return L, O


def _two_time(half, p0, w, photon, pairs_wanted=True) -> tuple:
    """(overlap, light, path of the state at the middle of every step, state at the end).

    half(j) = (exp(L dt/2), exp(O dt/2)) of step j; w = output rate x dt at the middle of every step; p0 = state at the
    start, populations then Re and Im of rho_sg. pairs_wanted False: the light alone, the overlap is NaN.
    """
    N, m, n = len(w), len(p0) - 2, len(photon)
    p, prev, prev_V = p0, None, None
    O = np.zeros((n + 1, N), complex)
    path = np.zeros((N, len(p0)))
    pairs = 0.0
    for j in range(N):
        U, V = half(j)
        p = U @ (p if j == 0 else prev @ p)
        if pairs_wanted:
            if j:
                O[:, :j] = V @ (prev_V @ O[:, :j])
                pairs += w[j] * float(w[:j] @ np.abs(O[:n, :j].sum(axis=0)) ** 2)
            O[:n, j] = p[photon]
            O[n, j] = p[m] - 1j * p[m + 1]
        path[j] = p
        prev, prev_V = U, V
    P_g = path[:, photon].sum(axis=1)
    light = float(w @ P_g)
    overlap = float((2.0 * pairs + np.sum((w * P_g) ** 2)) / light**2) if pairs_wanted and light > 0 else float("nan")
    return overlap, light, path, prev @ p


@dataclass(frozen=True)
class Release:
    """Everything that leaves through the output in one cycle with the real gate."""
    overlap: float              # of two such photons
    light: float                # photons per cycle of an ideal preparation
    regular_light: float        # nothing made after the step, output left open for the counting window
    late: float                 # share of the light made after the step, same clock
    hole_left: float            # chance of a hole in B at the end of the cycle
    photon_left: float          # chance of a photon in the cavity at the end of the cycle
    photon_shut: float          # photon still in the cavity when the output has closed, less its decay in the removal
    six_open: float             # share of the open phase with six electrons in B (hole not yet used); two stored: two


def real_release(dot, contact, step, storage, T_K, step_ps, *, line, distance_nm, lever, dipole_nm, wings,
                 wait_gain_meV, rc_ps, open_gain_meV, tail_ps, open_ps=0.0, close_ps=0.0, removal_gain_meV=0.0,
                 dt_ps=1.0, all_states=True, step_gain_meV=0.0) -> Release:
    """Release of the photon with the gate followed in time (6 terms of the late-light calculation of 26 Dec 2026) [DR].

    The gate level E(t), the gain of a hole that hops from A to B [meV], starts at wait_gain_meV, goes to 0 at the start
    of the step (step_ps, voltage edge included), to open_gain_meV at its end and, once the output has closed, to
    removal_gain_meV, each with exp(-t / rc_ps). At all times:
      the hop A <-> B runs at the hop line `line` (HopRates) at +-(E(t) - c) relative to E = 0, c = what the hop costs
      more with the electrons that are in B (_Model.hop_cost), as in gate_clock [DR];
      every line of B lies dipole_nm x E(t) / distance_nm (+ storage.detuning_meV) from the cavity [E: dipole length];
      the zero-phonon line couples with weight B2 of wings = (eps, A, B2) of phonon_wings, the side band enters as rates;
      the Fermi level of the electron contact moves by lever x E(t).
    The output opens at step_ps + step.hold_ps in storage.open_rise_ps. open_ps = 0: it stays open, and the run ends
    tail_ps after the ramp plus step.removal_ps. open_ps > 0 (time from the start of the opening until the output
    starts to close, at least the rise): it closes in close_ps with the gate at the open level, then the removal of
    step.removal_ps runs with the output closed, and the cycle ends.
    step_gain_meV: level of the step instead of 0 (the levels of the two dots do not line up).
    all_states False (for tests): the states of the step only, and the hop at +-E(t) with its Lorentzian share at E = 0.
    """
    for name, value in (("step_ps", step_ps), ("dt_ps", dt_ps), ("rc_ps", rc_ps), ("distance_nm", distance_nm),
                        ("tail_ps", tail_ps)):
        _positive(name, value)
    for name, value in (("wait_gain_meV", wait_gain_meV), ("open_gain_meV", open_gain_meV),
                        ("removal_gain_meV", removal_gain_meV), ("step_gain_meV", step_gain_meV), ("lever", lever),
                        ("dipole_nm", dipole_nm)):
        _finite(name, value)
    _nonneg("open_ps", open_ps)
    _nonneg("close_ps", close_ps)
    rise, hold, removal = storage.open_rise_ps, step.hold_ps, step.removal_ps
    if open_ps > 0.0 and open_ps < rise:
        raise ValueError(f"open_ps must be at least open_rise_ps = {rise:g} ps, got {open_ps}")
    _step_fits(step_ps, step)

    model = _Model(dot, contact, step, storage, T_K, all_states)
    nc, m = model.nc, 4 * model.nc
    photon = np.arange(_G * nc, m)
    eps, A, B2 = wings
    G2 = (storage.g_ueV * 1e-3) ** 2 / 2.0
    hop_forward = np.zeros_like(model.H)
    hop_forward[_S * nc:_X * nc, _A * nc:_S * nc] = model.H[_S * nc:_X * nc, _A * nc:_S * nc]
    hop_back = model.H - hop_forward
    at_resonance = line.rate(0.0)
    in_A, in_B = _A * nc + np.arange(nc), _S * nc + np.arange(nc)
    six = np.array([sum(c) == dot.stored for c in model.configs])

    def side(d):
        return 2.0 * math.pi * G2 * np.interp(-np.asarray(d, float), eps, A) / HBAR

    contacts = {}

    def classical(level):
        q = round(level / _CONTACT_STEP_MEV) * _CONTACT_STEP_MEV
        if q not in contacts:
            moved = replace(contact, fermi_offset_meV=contact.fermi_offset_meV + lever * q)
            contacts[q] = _Model(dot, moved, step, storage, T_K, all_states).W
        return contacts[q]

    def matrices(level, kappa_ueV, hop=True, emit=True):
        W = classical(level)
        if hop and all_states:
            W = W.copy()
            W[in_B, in_A] += np.asarray(line.rate(level - model.hop_cost), float) / at_resonance / step.hop_ps
            W[in_A, in_B] += (np.asarray(line.rate(model.hop_cost - level), float) / at_resonance / step.hop_ps
                              * (0.5 if step.holes == 2 else 1.0))
        elif hop:
            W = W + (line.rate(level) / at_resonance) * hop_forward + (line.rate(-level) / at_resonance) * hop_back
        return _step_matrices(W, model.decay, photon, model.s0, model.g0, model.lines if emit else [],
                              G2 * B2 if emit else 0.0, side if emit else None, storage.linewidth_ueV,
                              storage.kappa_int_ueV, kappa_ueV,
                              dipole_nm * level / distance_nm + storage.detuning_meV)

    start = np.zeros(m + 2)                     # the hole in the injector, gate at the wait level, output closed
    start[_A * nc + model.index[model.c0]] = 1.0
    start = expm(matrices(wait_gain_meV, storage.leak_ueV, hop=False)[0] * _PREP_PS) @ start

    opening = step_ps + hold
    cache = {}

    def run(close, regular, pairs_wanted):
        """close: the output closes (open_ps > 0); regular: nothing hops or is emitted after the step."""
        if close:
            t_shut = opening + open_ps
            t_removal = t_shut + close_ps
            t_end = t_removal + removal
        else:
            ramped = opening + rise + tail_ps
            # the reference run must not stop before the step has ended (a negative hold_ps starts the opening early)
            t_shut = t_removal = t_end = max(ramped, step_ps + tail_ps) if regular else ramped + removal
        N = int(round(t_end / dt_ps))
        if N < 1:
            raise ValueError(f"dt_ps must not exceed twice the length of the cycle, got {dt_ps}")
        t = (np.arange(N) + 0.5) * dt_ps
        frac = np.clip((t - opening) / rise, 0.0, 1.0) if rise > 0 else (t > opening).astype(float)
        if close:
            shut = np.clip(1.0 - (t - t_shut) / close_ps, 0.0, 1.0) if close_ps > 0 else 0.0
            frac = np.where(t > t_shut, shut, frac)
        kappa = storage.leak_ueV + (storage.kappa_out_ueV - storage.leak_ueV) * frac
        E = np.zeros(N)
        e, previous = wait_gain_meV, 0.0
        for j in range(N):
            target = step_gain_meV if t[j] < step_ps else (open_gain_meV if t[j] < t_removal else removal_gain_meV)
            e = target + (e - target) * math.exp(-(t[j] - previous) / rc_ps)
            previous, E[j] = t[j], e

        def half(j):
            on = t[j] < step_ps or not regular
            key = (round(float(E[j]), 5), round(float(kappa[j]), 5), bool(on))
            if key not in cache:
                L, O = matrices(float(E[j]), float(kappa[j]), hop=on, emit=on)
                cache[key] = expm(L * dt_ps / 2.0), expm(O * dt_ps / 2.0)
            return cache[key]

        overlap, light, path, end = _two_time(half, start, kappa * 1e-3 * dt_ps / HBAR, photon, pairs_wanted)
        return overlap, light, path, end, t, min(t_removal, t_end)

    closing = open_ps > 0.0
    overlap, light, path, _, t, t_removal = run(closing, False, True)
    regular_same = run(closing, True, False)[1]
    regular = run(False, True, False)[1]
    states = path[:, :m].reshape(len(t), 4, nc)
    before_photon = states[:, :_G].sum(axis=1)             # hole not yet used, per configuration
    window = (t >= opening) & (t < t_removal)
    if not window.any():
        window[-1] = True
    share = before_photon[window][:, six].sum(axis=1) / np.maximum(before_photon[window].sum(axis=1), 1e-30)
    last = states[-1]
    shut = int(np.searchsorted(t, t_removal)) - 1           # the last step before the removal
    decay = math.exp(-(storage.leak_ueV + storage.kappa_int_ueV) * 1e-3 / HBAR * max(t[-1] - t[shut], 0.0))
    return Release(
        overlap=overlap, light=light, regular_light=regular,
        late=1.0 - regular_same / light if light > 0 else float("nan"),
        hole_left=float(last[_S:_G].sum()), photon_left=float(last[_G].sum()),
        photon_shut=float(states[max(shut, 0), _G].sum()) * decay, six_open=float(share.mean()))


# ------------------------------------------------------------------ second photon

def _length(U_meV):
    return math.sqrt(math.pi / 2.0) * _COULOMB / U_meV


def pair_energy(U1, U2, d) -> float:
    """Coulomb energy [meV] of two s-type Gaussian charges of s-shell energies U1, U2 at distance d nm [DR]."""
    _positive("U1", U1)
    _positive("U2", U2)
    _nonneg("d", d)
    a = (_length(U1) ** 2 + _length(U2) ** 2) / 4.0
    return float(_COULOMB * 0.5 * math.sqrt(math.pi / a) * erfcx(d / (2.0 * math.sqrt(a))))


def attraction(dot, distance, U_hh_injector) -> tuple:
    """(V_s, V_p, V_d) [meV]: attraction of the electrons of B to a hole in the s shell of the injector [DR]."""
    if not isinstance(dot, StoredDot):
        raise ValueError(f"dot must be a StoredDot, got {type(dot).__name__}")
    _nonneg("distance", distance)
    _positive("U_hh_injector", U_hh_injector)
    Le, Lh = _length(dot.U_ee_meV), _length(U_hh_injector)
    a = (Le**2 + Lh**2) / 4.0
    top = math.sqrt(40.0 / a)
    u, w = np.polynomial.legendre.leggauss(200)
    q, w = 0.5 * top * (u + 1.0), 0.5 * top * w
    x = q**2 * Le**2 / 4.0
    d0 = 1.0 - 2.0 * x + x**2 / 2.0
    f_d = d0 if dot.d_places == 4 else (2.0 * d0 + (1.0 - x) ** 2) / 3.0
    weight = w * np.exp(-q * distance - q**2 * a)
    return tuple(float(_COULOMB * weight @ f) for f in (np.ones_like(x), 1.0 - x, f_d))


# piezoelectric constant e14 [C/m^2] of the host the sound waves travel in; a host not listed takes 0.045, the value of InAs
# [E]. InAlAs lattice matched to InP (In 0.52): 0.52 x 0.111 (InAs) + 0.48 x 0.055 (AlAs), magnitudes of the calculated
# constants of Caro, Schulz and O'Reilly, Phys. Rev. B 91, 075203 (2015) [DR]
HOST_E14 = {"InAlAs": 0.084}


@lru_cache(maxsize=32)
def hole_line(T, linewidth_ueV, extra_width_meV=0.6, distance_nm=6.5, length_nm=5.0, e14=0.045):
    """HopRates of a hole that moves distance_nm between two flat dots: acoustic and two LO phonons [DR, E]."""
    _positive("T", T)
    _nonneg("linewidth_ueV", linewidth_ueV)
    _nonneg("extra_width_meV", extra_width_meV)
    _positive("distance_nm", distance_nm)
    _positive("length_nm", length_nm)
    _positive("e14", e14)
    hbar, e, eps0 = 1.054571817e-34, 1.602176634e-19, 8.8541878128e-12
    D, eps, rho, cl, ct = 2.0 * e, 14.0, 5300.0, 4400.0, 2600.0                       # [E]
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
    return os1.hop_rates(None, T, linewidth_ueV, extra_width_meV, 5.0, extra_density=(HBAR * w, (J_dp + J_pz) * 1e-12),
                         lo_modes=(os1.LOMode(43.0, 0.077), os1.LOMode(30.0, 0.028)))


def second_hole(line, L1, L2, hop_ps, photon_ps, hole_ps) -> float:
    """Chance that the second hole of the injector hops as well; L1 after the first has gone, L2 before [DR]."""
    if not isinstance(line, os1.HopRates):
        raise ValueError(f"line must be a HopRates, got {type(line).__name__}")
    _finite("L1", L1)
    _finite("L2", L2)
    _positive("hop_ps", hop_ps)
    _nonneg("photon_ps", photon_ps)
    _nonneg("hole_ps", hole_ps)
    R0 = line.rate(0.0)
    return float((line.rate(-L1) / R0 * photon_ps + line.rate(-L2) / R0 * hole_ps) / hop_ps)


def count(arrived, p_second) -> tuple:
    """(p1, p2, g2); an upper value, every second hole counts as a photon [DR]."""
    _nonneg("arrived", arrived)
    _nonneg("p_second", p_second)
    p2 = arrived * min(p_second, 1.0)
    p1 = arrived - p2
    mean = p1 + 2.0 * p2
    return p1, p2, (2.0 * p2 / mean**2 if mean > 0 else float("nan"))


# ------------------------------------------------------------------ loading of the injector

_LOAD_C = np.array([[1.0, .73, .66, .60], [.73, .72, .66, .60], [.66, .66, .64, .60], [.60, .60, .60, .58]])   # [E]
_LOAD_PLACES = (2, 4, 6, 8)
_LOAD_E = np.arange(-160.0, 301.0, 1.0)      # meV, table of the removal energy above the band edge


@dataclass(frozen=True)
class Loading:
    chance: float
    edge_meV: float
    time_ps: float


@lru_cache(maxsize=32)
def _escape_table(T_K, gap_meV):
    """Escape rate times escape_ps of one hole of shells 0..3 on _LOAD_E [DR]."""
    E_LO, S, width = 43.0, 0.077, 2.0        # [E]
    n = 1.0 / math.expm1(min(E_LO / (KB * T_K), 690.0))
    dE = 0.5                                 # meV [A: numerical]
    E = np.arange(0.0, 420.0 + dE / 2, dE)
    trap = np.full(E.size, dE)
    trap[0] = trap[-1] = dE / 2
    form = np.stack([ir.shell_form(N, 2.0 * E / gap_meV) for N in range(4)], axis=1) * trap[:, None]
    out = np.zeros((_LOAD_E.size, 4))
    for k in range(-3, 9):
        w = math.exp(-S * (2 * n + 1)) * (S * (n + 1 if k >= 0 else n)) ** abs(k) / math.factorial(abs(k))
        sigma = math.sqrt(width**2 + 16.0 * abs(k)) / math.sqrt(8.0 * math.log(2.0))
        gauss = np.exp(-0.5 * ((_LOAD_E[:, None] - k * E_LO - E) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
        out += w * (gauss @ form)
    return out


def _chain(a, b, c, t):
    """(chance of more than N holes, chance of exactly N) after t for the chain N+2 -> N+1 -> N -> lost [DR]."""
    ea, eb, ec = np.exp(-a * t), np.exp(-b * t), np.exp(-c * t)
    above = ea + a / (b - a) * (ea - eb)
    exact = a * b * (ea / ((b - a) * (c - a)) + eb / ((a - b) * (c - b)) + ec / ((a - c) * (b - c)))
    return above, exact


def loading(levels_meV, U_meV, T_K, holes, surplus=0.01, escape_ps=40.0) -> Loading:
    """Chance that the injector holds exactly `holes` holes after the surplus has left into an emptied well.

    levels_meV = (0, l1, l2, l3) of the s, p, d, f shells. The band edge of the well is scanned from -6 to 90 meV
    above the removal energy of the last wanted hole; times above 800 ps are excluded. No allowed edge: chance 0.
    """
    levels = np.asarray(levels_meV, dtype=float)
    _finite("levels_meV", levels)
    if levels.shape != (4,) or not levels[1] > levels[0]:
        raise ValueError(f"levels_meV must be four numbers with the second above the first, got {levels_meV}")
    _nonneg("U_meV", U_meV)
    _positive("T_K", T_K)
    _one_of("holes", holes, (1, 2))
    _positive("surplus", surplus)
    if not surplus < 1:
        raise ValueError(f"surplus must be below 1, got {surplus}")
    _positive("escape_ps", escape_ps)
    table = _escape_table(float(T_K), float(levels[1] - levels[0]))
    off = _LOAD_C - np.diag(np.diag(_LOAD_C))

    def energy(n):
        return float(levels @ n + U_meV * (np.diag(_LOAD_C) @ (n * (n - 1) / 2.0) + 0.5 * n @ off @ n))

    def fillings(M):
        return [np.array(n) for n in product(*(range(min(p, M) + 1) for p in _LOAD_PLACES)) if sum(n) == M]

    r_last = energy(np.array([holes, 0, 0, 0])) - energy(np.array([holes - 1, 0, 0, 0]))
    edges = np.arange(-6.0, 91.0)
    rates = []
    for M in (holes + 2, holes + 1, holes):
        configs = fillings(M)
        E = np.array([energy(n) for n in configs])
        g = np.array([math.prod(comb(p, int(k)) for p, k in zip(_LOAD_PLACES, n)) for n in configs], dtype=float)
        P = g * np.exp(-(E - E.min()) / (KB * T_K))
        P /= P.sum()
        total = np.zeros(edges.size)
        for c, (n, pc) in enumerate(zip(configs, P)):
            for i in range(4):
                if n[i]:
                    removal = E[c] - energy(n - np.eye(4, dtype=int)[i])
                    total += pc * n[i] * np.interp(removal - r_last - edges, _LOAD_E, table[:, i])
        rates.append(total / escape_ps)
    a, b, c = rates
    a = np.maximum(a, 1e-30)
    b = np.where(np.abs(b - a) < 1e-7 * a, a * (1.0 + 1e-6), np.maximum(b, 1e-31))
    c = np.maximum(c, 1e-32)
    c = np.where((np.abs(c - a) < 1e-7 * a) | (np.abs(c - b) < 1e-7 * b), c * (1.0 + 2e-6), c)

    lo, hi = np.zeros(edges.size), np.full(edges.size, 800.0)
    ok = _chain(a, b, c, hi)[0] <= surplus
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        over = _chain(a, b, c, mid)[0] > surplus
        lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
    chance = np.where(ok, _chain(a, b, c, hi)[1], -1.0)
    i = int(np.argmax(chance))
    if not ok[i]:
        return Loading(0.0, float("nan"), float("nan"))
    return Loading(float(chance[i]), float(edges[i]), float(hi[i]))


# ------------------------------------------------------------------ phonon factor

@lru_cache(maxsize=32)
def phonon_factor(ph, T_K, linewidth_ueV, g_ueV, cutoff_meV=5.0, refill_ps=4.0, lifetime_ns=1.2) -> float:
    """Factor z by which acoustic phonon sidebands weaken g^2: same time spent by the electron without them [DR].

    Uses the process tensor of swept_cavity and oneway_cavity.run; ph = None returns 1.
    """
    _positive("T_K", T_K)
    _nonneg("linewidth_ueV", linewidth_ueV)
    _positive("g_ueV", g_ueV)
    _positive("cutoff_meV", cutoff_meV)
    _positive("refill_ps", refill_ps)
    _positive("lifetime_ns", lifetime_ns)
    if ph is None:
        return 1.0

    def time_in(bath, g):
        cycle = ow.Cycle(g_ueV=g, kappa_out_ueV=83.0, kappa_int_ueV=1.0, kappa_closed_ueV=0.2,
                         gamma_loss_ueV=sc.HBAR / (1000.0 * lifetime_ns), tau_load_ps=5.0, shift_meV=0.0,
                         open_at_ps=100.0, tail_ps=1.0)
        r = ow.run(bath, cycle, ow.Refill(time_ps=refill_ps, back_ratio=0.0), want_overlap=False)
        return float(np.sum(0.5 * (r.p_electron[1:] + r.p_electron[:-1]) * np.diff(r.t_ps)))

    full, bare = (sc.bath(p, T_K, dt_ps=0.2, memory_ps=12.0, width_ueV=linewidth_ueV, cutoff_meV=cutoff_meV)
                  for p in (ph, None))
    want = time_in(full, g_ueV)
    return float(brentq(lambda z: time_in(bare, g_ueV * math.sqrt(z)) - want, 0.05, 1.5, xtol=1e-3))
