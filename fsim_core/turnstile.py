"""Photon statistics of a pulsed electron-hole turnstile (single-electron-
turnstile drive, "SET") at any temperature, from a sequential-tunnelling master
equation, plus a Poisson-loading reference for the same dot.

State: (n_es, n_ep, n_hs, n_hp, tag), the occupation of the electron and hole s
shells (2 spin-orbitals) and p shells (4 spin-orbitals, at most cap_p carriers
kept). The one-electron one-hole s configuration is split into bright "B" and
dark "D". Units meV, ns, K. Bias of a phase: x = mu_n - eps_es,
y = mu_p - eps_hs. [DR] energies, rates and counting as in the turnstile
physics brief (2026-12-22).

Channels: tunnelling with a Fermi factor and an optionally energy-filtered
rate Gamma(E); over-barrier capture and escape (not blockaded); p -> s
relaxation with its detailed-balance reverse; s-s and p-p radiative
recombination; bright-dark spin flip.

Counting: the factorial-moment hierarchy of pulse_counting.py
(dp/dt = L p, dm1/dt = L m1 + J p, dm2/dt = L m2 + 2 J m1; generator rows =
to-state, columns = from-state) over the periodic steady state of one bias
cycle, with one jump operator per line weighted by its filter transmission.
[DR] Lorentzian lines through a top-hat filter; HOM from the whole-stream
overlap with optical coherence decaying at (K_i + K_j + gamma*)/2.

Literature. Turnstile: Yamamoto, Kim, Benson, Kan, 6th Int. Symp.
Nanostructures: Physics and Technology, St Petersburg 1998, pp. 518-523.
Parameter provenance is in DotParams.tags of INAS_GAAS and GAN_ALN. The
GaN/AlN electron s-p gap D_e = 200 meV is a value chosen inside a measured
range [V]; its charging energies, hole s-p gap and level depths are
UNSOURCED ([E]), and so are all GaN tunnel rates. The XX line sits 34 meV
BELOW X [V, "could be"]; larger GaN/AlN dots have XX above X [V], so the sign
depends on the dot.

Linewidths (linewidth_meV). InAs/GaAs: 0.0005 T + 8.6/(exp(36/kT) - 1),
[DR] through two [V] anchors of Bayer and Forchel, Phys. Rev. B 65, 041308
(2002) (about 30 ueV at 60 K, about 3 meV at room temperature); E_LO = 36 meV
[E]; shape [A]. GaN/AlN: (55/76.76) [1 + 0.018 T + 3570/(exp(102/kT) - 1)],
[V] form and constants of Tamariz et al., ACS Photonics 7, 1515 (2020),
rescaled [DR] to their ensemble mean of 55 meV at 300 K. InGaAsP/InP:
0.0005 T + 15.9/(exp(43/kT) - 1), [E], no data for this dot: the 300 K width
3.87 meV from a 340 fs dephasing time in an InAs/InP amplifier at 1.55 um
(Khanonkin et al., arXiv:1708.06254); the acoustic slope 0.5 ueV/K from
InGaAs/GaAs dots (Bayer and Forchel, Phys. Rev. B 65, 041308 (2002)).

NOT in the model: cotunnelling in the dynamics (only estimated in
error_budget), coherent tunnelling, lead heating, spectral diffusion. The
lifetime broadening of the levels is also neglected; a note is raised when it
is not small against kT.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from math import comb

import numpy as np
from scipy.linalg import expm

KB_MEV_K = 0.0861733262
HBAR_MEV_NS = 6.582119569e-4

LINES = ("X", "X-", "X+", "XX", "M", "P")
XCFG = (1, 0, 1, 0)
FILTER_MIN_MEV = 0.05          # [A] smallest filter width
EDGE_STEP_MIN_MEV = 0.5        # bias step of an edge piece: max of this and kT/2
_NO_PHOTONS = 1e-12            # photons per cycle below which ratios are undefined


def _require(ok: bool, name: str, rule: str) -> None:
    if not ok:
        raise ValueError(f"{name} must be {rule}")


@dataclass(frozen=True)
class DotParams:
    """Dot energies (meV), rates (1/ns), line offsets from X (meV), provenance."""
    U_ee: float
    U_hh: float
    U_eh: float
    kappa: float
    D_e: float
    D_h: float
    B_e: float
    B_h: float
    nu: float
    Gamma_r: float
    k_rel: float
    gamma_sf: float
    d_bd: float
    line_offsets: dict
    name: str
    tags: dict = field(default_factory=dict)
    k_nr: float = 0.0          # photonless decay (1/ns) of every radiative transition, scaled like Gamma_r

    def __post_init__(self):
        for f in ("nu", "Gamma_r", "k_rel", "gamma_sf", "k_nr"):
            _require(getattr(self, f) >= 0, f, ">= 0")
        _require(all(k in self.line_offsets for k in LINES[:-1]), "line_offsets",
                 "a dict with X, X-, X+, XX, M")


@dataclass(frozen=True)
class Phase:
    """One piece of the bias cycle. E_inj_* (meV) place a resonant injector;
    scale_* multiply the tunnel rates during the phase."""
    dt_ns: float
    x_meV: float
    y_meV: float
    E_inj_e: float | None = None
    E_inj_h: float | None = None
    scale_e: float = 1.0
    scale_h: float = 1.0

    def __post_init__(self):
        _require(self.dt_ns > 0, "dt_ns", "> 0")
        _require(self.scale_e >= 0, "scale_e", ">= 0")
        _require(self.scale_h >= 0, "scale_h", ">= 0")


@dataclass(frozen=True)
class Reservoirs:
    """Tunnel rates per spin-orbital (1/ns) [A design parameters], bypass
    fraction xi and half-width of the resonant injector, bias edge time."""
    Gamma_e: float
    Gamma_h: float
    xi: float = 1.0
    w_res_meV: float = 2.0
    t_rc_ns: float = 0.0

    def __post_init__(self):
        _require(self.Gamma_e >= 0, "Gamma_e", ">= 0")
        _require(self.Gamma_h >= 0, "Gamma_h", ">= 0")
        _require(0.0 <= self.xi <= 1.0, "xi", "in [0, 1]")
        _require(self.w_res_meV > 0, "w_res_meV", "> 0")
        _require(self.t_rc_ns >= 0, "t_rc_ns", ">= 0")


_DALGARNO = "Dalgarno et al., Phys. Rev. B 77, 245311 (2008)"
_WARBURTON = "Warburton et al., Phys. Rev. B 58, 16221 (1998)"
_BENSON = "Benson, Santori, Pelton, Yamamoto, Phys. Rev. Lett. 84, 2513 (2000)"
_HOLMES = "Holmes et al., Nano Lett. 14, 982 (2014)"
_VM03 = "Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003)"

INAS_GAAS = DotParams(
    U_ee=29.6, U_hh=30.4, U_eh=34.9, kappa=0.625, D_e=50.0, D_h=25.0,
    B_e=210.0, B_h=100.0, nu=1000.0, Gamma_r=1.0, k_rel=200.0, gamma_sf=0.01,
    d_bd=0.25,
    line_offsets={"X": 0.0, "X-": -5.3, "X+": 0.85, "XX": -2.2, "M": -2.2},
    name="InAs/GaAs",
    tags={
        "U_ee": f"V: {_DALGARNO}, 29.6 +/- 1.5 meV",
        "U_hh": f"V: {_DALGARNO}, 30.4 +/- 1.5 meV",
        "U_eh": f"V: {_DALGARNO}, E_eh exceeds E_ee by 5.3 +/- 0.4 meV",
        "kappa": f"DR: from the 2D parabolic shell gap of {_WARBURTON}",
        "D_e": f"V: {_WARBURTON}, hbar omega = 49.7 meV",
        "D_h": f"V: {_WARBURTON}, 25 meV",
        "B_e": f"V: {_BENSON} (a level assumed in that proposal)",
        "B_h": f"V: {_BENSON} (a level assumed in that proposal)",
        "nu": "E: 1 ps capture class",
        "Gamma_r": f"E: 0.8-1.3 ns lifetime class ({_DALGARNO}: 0.79 ns)",
        "k_rel": "E: 5 ps",
        "gamma_sf": "E: needs source",
        "d_bd": "A: needs source",
        "line_offsets": f"V: X-, X+, XX from {_DALGARNO}; A: M placed at XX",
    },
)

GAN_ALN = DotParams(
    U_ee=100.0, U_hh=110.0, U_eh=100.0, kappa=0.625, D_e=200.0, D_h=35.0,
    B_e=1000.0, B_h=500.0, nu=1000.0, Gamma_r=1.0, k_rel=200.0, gamma_sf=0.01,
    d_bd=1.0,
    line_offsets={"X": 0.0, "X-": 0.0, "X+": 10.0, "XX": -34.0, "M": -34.0},
    name="GaN/AlN",
    tags={
        "U_ee": "E: unsourced; between the classical disc (49) and the unscreened Gaussian integral (136) for a "
                "6-9 nm base",
        "U_hh": "E: unsourced; 50 to 125 meV (lower and upper brackets of the turnstile brief)",
        "U_eh": "E: unsourced; 50 to 104 meV (lower and upper brackets of the turnstile brief)",
        "kappa": f"DR: from the 2D parabolic shell gap of {_WARBURTON}",
        "D_e": "V: 150-230 meV measured s-p range for small thin dots, Vardi et al., Phys. Rev. B 80, 155439 "
               "(2009); 310 meV in Helman et al., Physica E 17, 60 (2003); 200 is a value chosen inside the range",
        "D_h": "E: unsourced; 17 to 100 meV",
        "B_e": f"E: unsourced depth, below the conduction offset of {_VM03}",
        "B_h": f"E: unsourced depth, below the valence offset of {_VM03}",
        "nu": "E: 1 ps capture class",
        "Gamma_r": f"E: 1-10 ns lifetime class ({_HOLMES}: about 0.3 ns)",
        "k_rel": "E: 5 ps",
        "gamma_sf": "E: needs source",
        "d_bd": "A: needs source",
        "line_offsets": f"V: XX 34 meV BELOW X from {_HOLMES} (\"could be\"); Kako et al., Appl. Phys. Lett. 85, "
                        "64 (2004) measure XX about 30 meV ABOVE X in larger dots, so the sign depends on the dot; "
                        "DR: X-, X+ from the U differences",
    },
)


def dot_params_from_levels(levels, *, Gamma_r: float = 1.0, k_nr: float = 0.0, dE_Xminus_meV: float = -0.6,
                           E_b_meV: float = 3.0, name: str = "InGaAsP/InP") -> DotParams:
    """DotParams of a dot from its solved levels (a dot_levels.DotLevels). [DR]
    Charging energies of Gaussian orbitals of in-plane sizes l = <r^2>^{1/2}:
    U_ee = C sqrt(pi/2)/l_e, U_hh = C sqrt(pi/2)/l_h, U_eh = C
    sqrt(pi)/hypot(l_e, l_h), C = 0.87 e^2/(4 pi eps0 eps_r); 0.87 corrects the
    Gaussian form factor. Shell gaps are the s-p splittings, depths the escape
    energies to the barrier. ValueError when a p shell is not bound."""
    missing = [c for c, ok in (("electron", levels.p_bound_e), ("hole", levels.p_bound_h)) if not ok]
    if missing:
        raise ValueError(f"turnstile: no bound {' or '.join(missing)} p shell in this dot: the shell spacing is "
                         "undefined (enlarge the dot or enter the energies manually)")
    l_e, l_h = levels.rms["e_r"], levels.rms["h_r"]
    C = 0.87 * 1439.96 / levels.eps_r                      # meV nm
    src = "DR: level solver and Gaussian Coulomb formulas, unmeasured dot (0.87 corrects the Gaussian form factor)"
    tags = {n: src for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}
    tags.update(kappa="A: fixed p-shell Coulomb factor", nu="E: 1 ps capture class", k_rel="E: 5 ps",
                gamma_sf="E: needs source", d_bd="E: needs source",
                line_offsets="E: X- entered, X+ +1.0 meV assumed [A]; XX and M at -E_b")
    return DotParams(
        U_ee=C * math.sqrt(math.pi / 2) / l_e, U_hh=C * math.sqrt(math.pi / 2) / l_h,
        U_eh=C * math.sqrt(math.pi) / math.hypot(l_e, l_h), kappa=0.86,
        D_e=levels.sp_split_e, D_h=levels.sp_split_h, B_e=levels.dE_e_barrier, B_h=levels.dE_h_barrier,
        nu=1000.0, Gamma_r=Gamma_r, k_rel=200.0, gamma_sf=0.01, d_bd=0.15,
        line_offsets={"X": 0.0, "X-": float(dE_Xminus_meV), "X+": 1.0, "XX": -float(E_b_meV), "M": -float(E_b_meV)},
        name=name, tags=tags, k_nr=k_nr)


def linewidth_meV(material_name: str, T_K: float) -> float:
    """Homogeneous FWHM w(T) in meV; sources in the module docstring."""
    _require(T_K > 0, "T_K", "> 0")
    kT = KB_MEV_K * T_K
    if material_name == "InAs/GaAs":
        return 0.0005 * T_K + 8.6 / math.expm1(36.0 / kT)
    if material_name == "GaN/AlN":
        return (55.0 / 76.76) * (1.0 + 0.018 * T_K + 3570.0 / math.expm1(102.0 / kT))
    if material_name == "InGaAsP/InP":
        return 0.0005 * T_K + 15.9 / math.expm1(43.0 / kT)
    raise ValueError(f"material_name must be 'InAs/GaAs', 'GaN/AlN' or 'InGaAsP/InP', not {material_name!r}")


# --------------------------------------------------------------- state space

def _states(cap_p: int) -> list:
    out = []
    for cfg in itertools.product(range(3), range(cap_p + 1), range(3), range(cap_p + 1)):
        if cfg == XCFG:
            out.extend([cfg + ("B",), cfg + ("D",)])
        else:
            out.append(cfg + ("",))
    return out


def _degeneracy(s) -> int:
    g = comb(2, s[0]) * comb(4, s[1]) * comb(2, s[2]) * comb(4, s[3])
    return g // 2 if s[4] else g


def _energy(dot: DotParams, s) -> float:
    """s-s pairs interact with U; every pair with a p carrier with kappa U."""
    es, ep, hs, hp, tag = s
    k = dot.kappa

    def like(a, b):
        return a * (a - 1) / 2 + k * (a * b + b * (b - 1) / 2)

    E = (dot.D_e * ep + dot.D_h * hp + dot.U_ee * like(es, ep) + dot.U_hh * like(hs, hp)
         - dot.U_eh * (es * hs + k * (es * hp + ep * hs + ep * hp)))
    return E - (dot.d_bd if tag == "D" else 0.0)


def _fermi(u: float) -> float:
    """1/(1 + exp(u)) without overflow."""
    if u > 0:
        a = math.exp(-u)
        return a / (1.0 + a)
    return 1.0 / (1.0 + math.exp(u))


def _line_label(s) -> str:
    if s[1] == 0 and s[3] == 0:
        return {(1, 1): "X", (2, 1): "X-", (1, 2): "X+", (2, 2): "XX"}[(s[0], s[2])]
    return "M"


def generator(dot: DotParams, res: Reservoirs, T_K: float, x: float, y: float, cap_p: int = 2, *,
              E_inj_e: float | None = None, E_inj_h: float | None = None,
              scale_e: float = 1.0, scale_h: float = 1.0, over_barrier_inflow: bool = True):
    """Static-bias generator. Returns (L, {line: J_line}, states); L includes
    every J, rows = to-state, columns = from-state."""
    _require(T_K > 0, "T_K", "> 0")
    _require(cap_p in (1, 2, 3, 4), "cap_p", "1, 2, 3 or 4")
    _require(scale_e >= 0, "scale_e", ">= 0")
    _require(scale_h >= 0, "scale_h", ">= 0")
    kT = KB_MEV_K * T_K
    states = _states(cap_p)
    n_states = len(states)
    idx = {s: i for i, s in enumerate(states)}
    E = [_energy(dot, s) for s in states]
    subs = {}                                   # configuration -> [(state index, weight)]
    for i, s in enumerate(states):
        subs.setdefault(s[:4], []).append((i, 0.5 if s[4] else 1.0))
    R = np.zeros((n_states, n_states))          # R[j, i] = rate i -> j
    J = {l: np.zeros((n_states, n_states)) for l in LINES}
    carriers = ((0, x, res.Gamma_e * scale_e, dot.B_e, E_inj_e),
                (2, y, res.Gamma_h * scale_h, dot.B_h, E_inj_h))

    for cfg in subs:
        for o, mu, G0, barrier, E_inj in carriers:
            for shell, d, cap in ((0, 2, 2), (1, 4, cap_p)):
                n = cfg[o + shell]
                if n >= cap:
                    continue
                c2 = list(cfg)
                c2[o + shell] += 1
                for ia, wa in subs[cfg]:
                    for ib, wb in subs[tuple(c2)]:
                        dE = E[ib] - E[ia]
                        Gam = G0
                        if res.xi < 1.0 and E_inj is not None:
                            Gam *= res.xi + (1.0 - res.xi) / (1.0 + ((dE - E_inj) / res.w_res_meV) ** 2)
                        u = (dE - mu) / kT
                        t_in = (d - n) * Gam * _fermi(u)
                        t_out = (n + 1) * Gam * _fermi(-u)
                        th_in = ((d - n) * dot.nu * math.exp(-max(barrier - mu, 0.0) / kT)
                                 if over_barrier_inflow else 0.0)
                        th_out = (n + 1) * dot.nu * math.exp(-max(barrier - dE, 0.0) / kT)
                        R[ib, ia] += (t_in + th_in) * wb
                        R[ia, ib] += (t_out + th_out) * wa
            # intradot relaxation p -> s and its detailed-balance reverse
            if cfg[o + 1] >= 1 and cfg[o] < 2:
                c2 = list(cfg)
                c2[o + 1] -= 1
                c2[o] += 1
                bare = dot.k_rel * cfg[o + 1] * (2 - cfg[o]) / 2
                for ia, wa in subs[cfg]:
                    for ib, wb in subs[tuple(c2)]:
                        down = E[ia] - E[ib]
                        g_ab = _degeneracy(states[ia]) / _degeneracy(states[ib])
                        if down >= 0:
                            w_ab = bare * wb
                            w_ba = w_ab * g_ab * math.exp(-down / kT)
                        else:
                            w_ba = bare * wa
                            w_ab = w_ba / g_ab * math.exp(down / kT)
                        R[ib, ia] += w_ab
                        R[ia, ib] += w_ba
        # radiative s-s
        if cfg[0] >= 1 and cfg[2] >= 1:
            c2 = (cfg[0] - 1, cfg[1], cfg[2] - 1, cfg[3])
            for ia, _ in subs[cfg]:
                s = states[ia]
                if s[4]:
                    rate = dot.Gamma_r if s[4] == "B" else 0.0
                else:
                    rate = dot.Gamma_r * cfg[0] * cfg[2] / 2
                targets = [(idx[XCFG + ("B",)], 1.0)] if cfg == (2, 0, 2, 0) else subs[c2]
                for ib, wb in targets:
                    J[_line_label(s)][ib, ia] += rate * wb
        # radiative p-p
        if cfg[1] >= 1 and cfg[3] >= 1:
            c2 = (cfg[0], cfg[1] - 1, cfg[2], cfg[3] - 1)
            for ia, _ in subs[cfg]:
                for ib, wb in subs[c2]:
                    J["P"][ib, ia] += dot.Gamma_r * cfg[1] * cfg[3] / 4 * wb

    iB, iD = idx[XCFG + ("B",)], idx[XCFG + ("D",)]
    R[iD, iB] += dot.gamma_sf
    R[iB, iD] += dot.gamma_sf * math.exp(-dot.d_bd / kT)
    for l in LINES:
        R += J[l]
    if dot.k_nr > 0 and dot.Gamma_r > 0:        # photonless copy of each radiative transition: in L, never in J
        R += dot.k_nr / dot.Gamma_r * sum(J.values())
    np.fill_diagonal(R, 0.0)
    L = R - np.diag(R.sum(axis=0))
    return L, J, states


# ----------------------------------------------------------------- protocols

def seed_and_hold(dot: DotParams, T_K: float, x_seed: float, x_hold: float, y_hold: float,
                  t_reset_ns: float, t_seed_ns: float, t_hold_ns: float) -> tuple:
    """Reset (holes off), seed one electron (holes off), complete and hold."""
    _require(T_K > 0, "T_K", "> 0")
    for name, t in (("t_reset_ns", t_reset_ns), ("t_seed_ns", t_seed_ns), ("t_hold_ns", t_hold_ns)):
        _require(t > 0, name, "> 0")
    y_off = -(dot.U_eh + 12 * KB_MEV_K * T_K + 30.0)
    return (Phase(t_reset_ns, x_hold, y_off), Phase(t_seed_ns, x_seed, y_off),
            Phase(t_hold_ns, x_hold, y_hold))


def two_terminal(x0: float, y0: float, dV_meV: float, lever: float,
                 t1_ns: float, t2_ns: float) -> tuple:
    """One voltage knob: (x0, y0) then (x0 + lever dV, y0 + (1 - lever) dV)."""
    _require(0.0 < lever < 1.0, "lever", "in (0, 1)")
    _require(t1_ns > 0, "t1_ns", "> 0")
    _require(t2_ns > 0, "t2_ns", "> 0")
    return (Phase(t1_ns, x0, y0), Phase(t2_ns, x0 + lever * dV_meV, y0 + (1.0 - lever) * dV_meV))


def _segments(phases, t_rc: float, refine: int, step_meV: float) -> list:
    """With a bias edge time, each phase relaxes exponentially from the previous
    end value (periodic); returns phases cut into constant-bias pieces. Time
    intervals in units of t_rc are cut again, at equal bias steps, until no bias
    moves by more than step_meV in a piece; each piece takes its time average."""
    if t_rc <= 0:
        return list(phases)
    xe = ye = 0.0
    for p in phases:
        a = math.exp(-p.dt_ns / t_rc)
        xe, ye = p.x_meV + (xe - p.x_meV) * a, p.y_meV + (ye - p.y_meV) * a
    norm = -math.expm1(-sum(p.dt_ns for p in phases) / t_rc)
    xe, ye = xe / norm, ye / norm
    out = []
    for p in phases:
        edges = sorted({0.0, p.dt_ns} | {min(p.dt_ns, t_rc * q) for q in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5)})
        for lo, hi in zip(edges[:-1], edges[1:]):
            d_lo, d_hi = math.exp(-lo / t_rc), math.exp(-hi / t_rc)
            moved = max(abs(xe - p.x_meV), abs(ye - p.y_meV)) * (d_lo - d_hi)
            n = max(1, math.ceil(moved / step_meV)) * refine
            cuts = [lo] + [-t_rc * math.log(d_lo + (d_hi - d_lo) * k / n) for k in range(1, n)] + [hi]
            for a, b in zip(cuts[:-1], cuts[1:]):
                mean = t_rc * (math.exp(-a / t_rc) - math.exp(-b / t_rc)) / (b - a)
                out.append(Phase(b - a, p.x_meV + (xe - p.x_meV) * mean, p.y_meV + (ye - p.y_meV) * mean,
                                 p.E_inj_e, p.E_inj_h, p.scale_e, p.scale_h))
        a = math.exp(-p.dt_ns / t_rc)
        xe, ye = p.x_meV + (xe - p.x_meV) * a, p.y_meV + (ye - p.y_meV) * a
    return out


# ------------------------------------------------------------------ counting

def _stationary(rates: np.ndarray, start: int, floor: float):
    """Stationary vector of a chain with rates[j, i] = i -> j (diagonal ignored),
    on the closed class reached from `start`, by Grassmann-Taksar-Heyman
    elimination (no subtractions). Returns (p, unique)."""
    n = rates.shape[0]
    reach = (rates.T > floor) | np.eye(n, dtype=bool)          # reach[i, j]: i leads to j
    while True:
        nxt = (reach.astype(np.int32) @ reach.astype(np.int32)) > 0
        if np.array_equal(nxt, reach):
            break
        reach = nxt
    closed = [i for i in np.nonzero(reach[start])[0] if np.all(reach[reach[i], i])]
    members = np.nonzero(reach[closed[0]])[0]
    unique = len(members) == len(closed)
    P = np.clip(rates.T[np.ix_(members, members)], 0.0, None)
    m = len(members)
    for k in range(m - 1, 0, -1):
        P[:k, k] /= P[k, :k].sum()
        P[:k, :k] += np.outer(P[:k, k], P[k, :k])
    pi = np.zeros(m)
    pi[0] = 1.0
    for k in range(1, m):
        pi[k] = pi[:k] @ P[:k, k]
    p = np.zeros(n)
    p[members] = pi / pi.sum()
    return p, unique


def _decay_rate(dot: DotParams) -> float:
    """Total s-s recombination rate (1/ns), radiative plus photonless."""
    return dot.Gamma_r + (dot.k_nr if dot.Gamma_r > 0 else 0.0)


def _transmissions(dot: DotParams, fwhm_meV: float, target: str, filter_scale: float) -> dict:
    """Fraction of each Lorentzian line inside a top-hat filter on the target."""
    w = fwhm_meV + HBAR_MEV_NS * _decay_rate(dot)
    W_f = max(filter_scale * w, FILTER_MIN_MEV)
    offsets = dict(dot.line_offsets)
    offsets["P"] = dot.D_e + dot.D_h
    return {l: (math.atan2(offsets[l] - offsets[target] + W_f / 2, w / 2)
                - math.atan2(offsets[l] - offsets[target] - W_f / 2, w / 2)) / math.pi
            for l in LINES}


def _check_optics(fwhm_meV: float, target: str, filter_scale: float) -> None:
    _require(fwhm_meV >= 0, "fwhm_meV", ">= 0")
    _require(target in LINES, "target", f"one of {LINES}")
    _require(filter_scale >= 0, "filter_scale", ">= 0")


def _count(segs, p0: np.ndarray, trans: dict, target: str) -> dict:
    """segs: [(L, J, dt)]. Counting over one period starting from p0."""
    n = len(p0)
    Z = np.zeros((n, n))
    zero = np.zeros(n)
    v_det = np.concatenate([p0, zero, zero])
    v_all = v_det.copy()
    N = {l: 0.0 for l in LINES}
    for L, J, dt in segs:
        p_in = v_det[:n]
        q = (expm(np.block([[L, Z], [np.eye(n), Z]]) * dt) @ np.concatenate([p_in, zero]))[n:]
        for l in LINES:
            N[l] += float((J[l] @ q).sum())
        J_det = sum(trans[l] * J[l] for l in LINES)
        J_all = sum(J[l] for l in LINES)
        v_det = expm(np.block([[L, Z, Z], [J_det, L, Z], [Z, 2 * J_det, L]]) * dt) @ v_det
        v_all = expm(np.block([[L, Z, Z], [J_all, L, Z], [Z, 2 * J_all, L]]) * dt) @ v_all
    m1, m2 = float(v_det[n:2 * n].sum()), float(v_det[2 * n:].sum())
    a1, a2 = float(v_all[n:2 * n].sum()), float(v_all[2 * n:].sum())
    notes = []
    g2f = m2 / m1 ** 2 if m1 > _NO_PHOTONS else float("nan")
    g2a = a2 / a1 ** 2 if a1 > _NO_PHOTONS else float("nan")
    if math.isnan(g2f):
        notes.append("g2_filtered undefined: no detected photons")
    if math.isnan(g2a):
        notes.append("g2_all undefined: no emitted photons")
    return dict(g2_filtered=g2f, g2_all=g2a, n_emitted=N[target], n_detected=m1,
                n_by_line=N, transmissions=trans, notes=notes)


# ----------------------------------------------------------------------- HOM

def _exp_moments(x: np.ndarray):
    """M_n = int_0^1 s^n exp(-x s) ds for n = 0, 1, 2."""
    small = x <= 0.5
    big = np.where(small, 1.0, x)
    ex = np.exp(-big)
    m0 = -np.expm1(-big) / big
    m1 = (m0 - ex) / big
    m2 = (2 * m1 - ex) / big
    xs = np.where(small, x, 0.0)
    series = [np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)]
    term = np.ones_like(x)
    for j in range(14):
        for k in range(3):
            series[k] += term / (k + j + 1)
        term = term * (-xs) / (j + 1)
    return tuple(np.where(small, s, m) for s, m in zip(series, (m0, m1, m2)))


def _hom_pass(segs, p0, ii, jj, r, gstars, n_base: int, per_level: int):
    """One grid resolution. Steps start fine at each bias switch and double up
    to dt / n_base. I(t) is exact (piecewise-constant K); p^2 is quadratic over
    each step."""
    p = p0
    steps = []
    for L, _, dt in segs:
        K = -np.diag(L)
        k = np.concatenate([K[ii] + K[jj] + g for g in gstars])
        h_max = dt / n_base
        level = int(min(40, max(0, math.ceil(math.log2(max(h_max * K.max(), 1.0))))))
        cache = {}
        t, count = 0.0, 0
        while dt - t > 1e-12 * dt:
            h = h_max / 2 ** level
            last = h >= dt - t
            if last:
                h = dt - t
            if h not in cache:
                cache[h] = expm(L * (h / 2))
            pm = cache[h] @ p
            pe = cache[h] @ pm
            steps.append((h, k, p[ii], pm[ii], pe[ii]))
            p, t, count = pe, (dt if last else t + h), count + 1
            if level > 0 and count >= per_level:
                level, count = level - 1, 0
    # periodic I: one backward sweep from I = 0 fixes the value at the period end
    cur = 0.0
    total = 0.0
    for h, k, *_ in reversed(steps):
        cur = 1.0 / k + (cur - 1.0 / k) * np.exp(-k * h)
        total = total + k * h
    cur = cur / -np.expm1(-total)
    S = 0.0
    N = 0.0
    rep = len(gstars)
    for h, k, ps, pm, pe in reversed(steps):
        fs, fm, fe = (np.tile(a ** 2, rep) for a in (ps, pm, pe))
        m0, m1, m2 = _exp_moments(k * h)
        # in u = h - t: value at u = 0 is the step end
        tail = h * (fe * m0 + (-3 * fe + 4 * fm - fs) * m1 + (2 * fe - 4 * fm + 2 * fs) * m2)
        S = S + h * (fs + 4 * fm + fe) / 6 / k + (cur - 1.0 / k) * tail
        N += float(r @ (ps + 4 * pm + pe)) * h / 6
        cur = 1.0 / k + (cur - 1.0 / k) * np.exp(-k * h)
    if N <= _NO_PHOTONS:
        return None
    S = S.reshape(rep, len(r))
    return 2.0 * (S @ (r ** 2)) / N ** 2


def _hom(segs, p0, target: str, gstar: float):
    """(M, M with gamma* = 0, notes); refined until both move by < 1e-3."""
    JT = segs[0][1][target]
    jj, ii = np.nonzero(JT)                       # transition i -> j of the target line
    r = JT[jj, ii]
    nan = float("nan")
    if len(r) == 0:
        return nan, nan, ["hom undefined: the target line has no transitions"]
    n_base, per_level, prev = 32, 4, None
    for _ in range(6):
        cur = _hom_pass(segs, p0, ii, jj, r, (gstar, 0.0), n_base, per_level)
        if cur is None:
            return nan, nan, ["hom undefined: no target-line photons"]
        if prev is not None and np.all(np.abs(cur - prev) < 1e-3 * np.abs(cur)):
            return float(cur[0]), float(cur[1]), []
        prev, n_base, per_level = cur, 2 * n_base, 2 * per_level
    return float(prev[0]), float(prev[1]), ["hom time grid not converged to 1e-3"]


# ------------------------------------------------------------------- results

def _broadening_note(res: Reservoirs, phases, T_K: float) -> list:
    G = max(max(res.Gamma_e * p.scale_e, res.Gamma_h * p.scale_h) for p in phases)
    if HBAR_MEV_NS * G / (KB_MEV_K * T_K) > 0.1:
        return ["lifetime broadening not small: sequential tunnelling outside its range"]
    return []


def turnstile_cycle(dot: DotParams, res: Reservoirs, phases, T_K: float, fwhm_meV: float, *,
                    target: str = "X", filter_scale: float = 1.0, cap_p: int = 2,
                    hom: bool = False, edge_refine: int = 1) -> dict:
    """Periodic steady state of the bias cycle and its photon statistics.
    fwhm_meV is the line width w(T); edge_refine subdivides the bias-edge
    pieces used when res.t_rc_ns > 0. Also returns p_start."""
    _require(T_K > 0, "T_K", "> 0")
    _require(cap_p in (1, 2, 3, 4), "cap_p", "1, 2, 3 or 4")
    _check_optics(fwhm_meV, target, filter_scale)
    phases = tuple(phases)
    _require(len(phases) > 0, "phases", "non-empty")
    _require(edge_refine >= 1, "edge_refine", ">= 1")
    segs = []
    step = max(EDGE_STEP_MIN_MEV, 0.5 * KB_MEV_K * T_K)
    for p in _segments(phases, res.t_rc_ns, edge_refine, step):
        L, J, states = generator(dot, res, T_K, p.x_meV, p.y_meV, cap_p, E_inj_e=p.E_inj_e,
                                 E_inj_h=p.E_inj_h, scale_e=p.scale_e, scale_h=p.scale_h)
        segs.append((L, J, p.dt_ns))
    Phi = np.eye(len(states))
    for L, _, dt in segs:
        Phi = expm(L * dt) @ Phi
    p0, unique = _stationary(Phi, states.index((0, 0, 0, 0, "")), 1e-13)
    out = _count(segs, p0, _transmissions(dot, fwhm_meV, target, filter_scale), target)
    notes = out["notes"] + _broadening_note(res, phases, T_K)
    if not unique:
        notes.append("periodic steady state not unique: took the class reached from the empty dot")
    if hom:
        gstar = fwhm_meV / HBAR_MEV_NS
        M, M_inj, hom_notes = _hom(segs, p0, target, gstar)
        G_line = _decay_rate(dot) * (2 if target == "XX" else 1)
        ceiling = G_line / (G_line + gstar) if G_line + gstar > 0 else float("nan")
        out.update(hom=M, hom_dephasing_ceiling=ceiling, hom_injection_factor=M_inj)
        notes += hom_notes
    out.update(period_ns=sum(p.dt_ns for p in phases), notes=tuple(notes), p_start=p0)
    return out


def poisson_reference(dot: DotParams, T_K: float, fwhm_meV: float, mu: float, period_ns: float, *,
                      target: str = "X", filter_scale: float = 1.0, cap_p: int = 2) -> dict:
    """The same dot, isolated from the leads (no inflow), loaded instantaneously
    once per period with a Poisson(mu) number of electron-hole pairs."""
    _require(T_K > 0, "T_K", "> 0")
    _require(cap_p in (1, 2, 3, 4), "cap_p", "1, 2, 3 or 4")
    _require(mu >= 0, "mu", ">= 0")
    _require(period_ns > 0, "period_ns", "> 0")
    _check_optics(fwhm_meV, target, filter_scale)
    L, J, states = generator(dot, Reservoirs(0.0, 0.0), T_K, 0.0, 0.0, cap_p, over_barrier_inflow=False)
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    A = np.zeros((n, n))                        # one pair: each carrier to s, else p, else lost
    for i, (es, ep, hs, hp, _) in enumerate(states):
        e = (es + 1, ep) if es < 2 else (es, min(ep + 1, cap_p))
        h = (hs + 1, hp) if hs < 2 else (hs, min(hp + 1, cap_p))
        cfg = e + h
        if cfg == (es, ep, hs, hp):
            A[i, i] += 1.0
        elif cfg == XCFG:
            A[idx[cfg + ("B",)], i] += 0.5
            A[idx[cfg + ("D",)], i] += 0.5
        else:
            A[idx[cfg + ("",)], i] += 1.0
    load = expm(mu * (A - np.eye(n)))
    p0, unique = _stationary(expm(L * period_ns) @ load, idx[(0, 0, 0, 0, "")], 1e-13)
    out = _count([(L, J, period_ns)], load @ p0, _transmissions(dot, fwhm_meV, target, filter_scale), target)
    if not unique:
        out["notes"].append("periodic steady state not unique: took the class reached from the empty dot")
    out.update(period_ns=period_ns, notes=tuple(out["notes"]))
    return out


def error_budget(dot: DotParams, res: Reservoirs, phases, T_K: float) -> dict:
    """[DR] per-cycle error estimates and validity ratios (order of magnitude).
    The last phase is taken as the hold phase."""
    _require(T_K > 0, "T_K", "> 0")
    phases = tuple(phases)
    _require(len(phases) > 0, "phases", "non-empty")
    kT = KB_MEV_K * T_K
    hold = phases[-1]
    notes = []
    eps_hold = 0.0
    eps_cot = 0.0
    for bias, U_like, G, label in ((hold.x_meV, dot.U_ee, res.Gamma_e * hold.scale_e, "electron"),
                                   (hold.y_meV, dot.U_hh, res.Gamma_h * hold.scale_h, "hole")):
        # hold window -U_eh < bias < min(0, U - U_eh); delta = distance to its nearer edge
        delta = min(bias + dot.U_eh, min(0.0, U_like - dot.U_eh) - bias)
        if delta <= 0:
            notes.append(f"{label} bias of the hold phase is outside the hold window")
            delta = 0.0
        eps_hold += hold.dt_ns * 2 * G * math.exp(-delta / kT)
        if delta > 0:
            eps_cot += hold.dt_ns * G * (HBAR_MEV_NS * G / delta) * (kT / delta) / (2 * math.pi)
        else:
            eps_cot = float("nan")
    eps_th = sum(p.dt_ns * 2 * dot.nu * (math.exp(-max(dot.B_e - p.x_meV, 0.0) / kT)
                                         + math.exp(-max(dot.B_h - p.y_meV, 0.0) / kT))
                 for p in phases)
    G_max = max(max(res.Gamma_e * p.scale_e, res.Gamma_h * p.scale_h) for p in phases)
    U_min = min(dot.U_ee, dot.U_hh)
    if U_min <= 0:
        notes.append("hbarGamma_over_U undefined: charging energy not positive")
    return dict(eps_seed=_fermi(dot.U_ee / (2 * kT)), eps_hold=eps_hold, eps_th=eps_th, eps_cot=eps_cot,
                hbarGamma_over_kT=HBAR_MEV_NS * G_max / kT,
                hbarGamma_over_U=HBAR_MEV_NS * G_max / U_min if U_min > 0 else float("nan"),
                t_rc_Gamma=res.t_rc_ns * G_max,
                notes=tuple(notes + _broadening_note(res, phases, T_K)))
