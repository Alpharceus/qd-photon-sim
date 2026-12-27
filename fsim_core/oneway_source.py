"""The whole clock cycle of the one-way single-photon source: a vertical pair of dots and a staircase clock.

fsim_core.oneway_cavity starts with one electron that is already on its way. This module adds what comes before and
around it: an injector dot A that holds two electrons, an optical dot B that holds about six holes, thermal scatter
of both charge numbers, tunnelling with the phonon line shape, and a staircase of the injector level that delivers
exactly one electron. All numbers are per clock cycle.

Part A, energies (constant-interaction model, meV). With nA electrons in A, nB in B and N holes in B, a hop A -> B
gains, for a level E(t) of the injector [DR],

    gain = E(t) + U_inj (nA - 2) - U_ee nB - V_ee (nA - 2 - nB) + per_hole (N - 6)
    per_hole = k_p U_eh - V_eh,   per_electron = U_inj - V_ee,   lock = per_electron + per_hole

Part B: charge numbers of a dot in equilibrium with its contact (shells s, p, d; grand canonical).

Part C: golden-rule hop rate from the phonon line shape. R(x) [1/(ps meV^2)] times tunnel_meV^2 is a rate [DR]:

    R(x) = (2 / hbar^2) Re int_0^inf dt exp(i x t / hbar - G0(t))
    G0(t) = int J(w)/w^2 [coth(hbar w / 2 k_B T)(1 - cos w t) + i sin w t] dw

Part D: classical master equation for the charge and the photon count over the clock.

Part E: the cycle with exact phonons. The states are S (electron still in A) and the E, V, F of oneway_cavity, with

    d rho_SS = -h_in rho_SS + h_out rho_EE,   d rho_EE = ... + h_in rho_SS - h_out rho_EE
    rho_EV and the first two-time component O1 decay by an extra h_out / 2
    h_in = min(nA, 2) tunnel^2 R(gain),   h_out = tunnel^2 R(-gain),   gain with nB = 0

Part C also holds the polar optical (LO) phonons of the hop. The moving charge rho_B - rho_A has a field energy
C_vac W_r in region r (the two dot discs, or the rest), C_vac = e^2 / (4 pi eps0) = 1439.96 meV nm, and [DR]

    lam_r = C_vac W_r (1 / eps_inf - 1 / eps_0),   S = lam / hbar w,   J_LO(w) = sum S w^2 p(w)

with p a normalised Gaussian at the mode, full width 1 / lifetime, cut at 6 sigma.

S does not couple to the bath. The light is a mixture of the starting charge numbers (nA, N): G1(t', t) is the sum
of weight x G1 of each start. The two-time recursion runs over pairs of starts whose later propagators differ, in a
bath reduced by balanced truncation of the process tensor [A: numerical].

Units: energies in ueV unless the name says meV, times in ps, temperature in K. Times count from the start of the
clock. Nothing here is wired into the composable engine or the Studio.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import comb

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import erfcx, expit, j0, j1

from fsim_core import oneway_cavity as ow
from fsim_core import qd_gf
from fsim_core import swept_cavity as sc

HBAR, KB = sc.HBAR, sc.KB
HBAR_MEV = HBAR * 1e-3                    # meV ps
KB_MEV = KB * 1e-3                        # meV / K
_HB2_2M0 = 38.09982                       # hbar^2 / 2 m0 [meV nm^2]
_COULOMB = 1439.96                        # e^2 / (4 pi eps0) [meV nm]

_SHELL_STATES = (2, 4, 6)                 # s, p, d
_NMAX = 12

_RATE_DT = 0.004                          # ps, time step of the line shape [A: numerical]
_RATE_T = 60.0                            # ps, shortest range of the time integral [A: numerical]
_RATE_NT = 2 ** 19                        # FFT length: frequency step 2 pi / (N dt), up to pi / dt [A: numerical]
_RATE_X = 120.0                           # meV, half width of the rate table

_PHOTON_STATES = 3                        # photons 0, 1, 2 in the counting
_NA, _NB, _NN = 6, 3, 9                   # nA 0..5, nB 0..2, N 2..10

_SS = 5                                   # oneway_cavity's five components, then S
_J = np.array([0, 1, 2, 3, 0, 0])         # bath tensor of each component
_ROUND = 6                                # decimals of rates in 1/ps that count as the same propagator [A: numerical]
_HSV_TOL = 3e-7                           # relative cut of the balanced truncation [A: numerical]


# ------------------------------------------------------------------ Part A: energies of the pair

@dataclass(frozen=True)
class DotPair:
    """Energies of the vertical pair [meV]: optical dot B, injector A, their Coulomb and tunnel coupling."""
    U_ee_meV: float
    U_hh_meV: float
    U_eh_meV: float
    hole_gap_meV: float             # hole s-p gap: shells and refill
    U_inj_meV: float                # injector charging energy
    inj_gap_meV: float              # injector electron s-p gap
    V_ee_meV: float                 # injector electron with an electron of the optical dot
    V_eh_meV: float                 # injector electron with a hole of the optical dot
    tunnel_meV: float
    k_p: float = 0.85               # attraction of a p hole relative to an s hole [A]

    @property
    def per_hole_meV(self) -> float:
        return self.k_p * self.U_eh_meV - self.V_eh_meV

    @property
    def per_electron_meV(self) -> float:
        return self.U_inj_meV - self.V_ee_meV

    @property
    def lock_meV(self) -> float:
        """What the next hop loses after one electron and its photon."""
        return self.per_electron_meV + self.per_hole_meV


def coulomb_meV(l_nm, z_nm, eps_r=12.5) -> float:
    """Coulomb energy of two Gaussian charge clouds (density exp(-rho^2 / l^2)) at plane distance z [DR]."""
    sc._positive("l_nm", l_nm)
    sc._nonneg("z_nm", z_nm)
    sc._positive("eps_r", eps_r)
    v = _COULOMB / eps_r * np.sqrt(np.pi / 2.0) / l_nm * erfcx(np.asarray(z_nm, dtype=float) / (np.sqrt(2.0) * l_nm))
    return float(v) if np.ndim(v) == 0 else v


def _separations(height_nm):
    """(z, weight): distribution of |z1 - z2| for two independent densities cos^2(pi z / h) on a well of width h."""
    x, w = np.polynomial.legendre.leggauss(48)
    s = 0.5 * height_nm * (x + 1.0)
    ws = 0.5 * height_nm * w
    half = 0.5 * (height_nm - s)                        # z runs from -h/2 to h/2 - s
    z = -0.5 * height_nm + half[:, None] * (x + 1.0)
    density = lambda u: 2.0 / height_nm * np.cos(np.pi * u / height_nm) ** 2
    corr = (density(z) * density(z + s[:, None])) @ w * half
    return s, 2.0 * corr * ws


def lateral_width_nm(U_meV, height_nm, eps_r=12.5) -> float:
    """Lateral Gaussian width l of the carriers whose vertical average of coulomb_meV equals U_meV [DR]."""
    sc._positive("U_meV", U_meV)
    sc._positive("height_nm", height_nm)
    z, w = _separations(height_nm)
    return float(brentq(lambda l: w @ coulomb_meV(l, z, eps_r) - U_meV, 1e-2, 1e3, xtol=1e-12))


def tunnel_coupling_meV(height_nm, barrier_nm, depth_meV, m_well=0.05, m_barrier=0.08) -> float:
    """Half the splitting of the two lowest states of two equal wells [DR].

    Effective-mass equation with mass m_well in the wells and m_barrier outside, psi and psi'/m continuous. The well
    depth is such that the level of one well lies depth_meV below the barrier top.
    """
    for name, v in (("height_nm", height_nm), ("barrier_nm", barrier_nm), ("depth_meV", depth_meV),
                    ("m_well", m_well), ("m_barrier", m_barrier)):
        sc._positive(name, v)
    h, a = float(height_nm), 0.5 * float(barrier_nm)
    q = np.sqrt(depth_meV * m_barrier / _HB2_2M0)
    edge = np.pi / h
    k = brentq(lambda k: k * np.tan(0.5 * k * h) - q * m_well / m_barrier, 1e-9, edge * (1.0 - 1e-12), xtol=1e-15)
    V0 = depth_meV + _HB2_2M0 * k**2 / m_well

    def mismatch(E, odd):
        qq = np.sqrt(-E * m_barrier / _HB2_2M0)
        kk = np.sqrt((V0 + E) * m_well / _HB2_2M0)
        t = np.tanh(qq * a)
        y = qq / m_barrier * (1.0 / t if odd else t) * m_well          # psi'/psi just inside the well
        c, s = np.cos(kk * h), np.sin(kk * h)
        return (-kk * s + y * c) / m_well + qq / m_barrier * (c + y / kk * s)

    grid = np.linspace(-V0 * (1.0 - 1e-9), -V0 * 1e-9, 4000)
    levels = []
    for odd in (False, True):
        f = np.array([mismatch(E, odd) for E in grid])
        i = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if i.size == 0:
            raise ValueError("depth_meV gives no pair of bound states in the two wells")
        levels.append(brentq(mismatch, grid[i[0]], grid[i[0] + 1], args=(odd,), xtol=1e-12))
    return float(0.5 * abs(levels[1] - levels[0]))


def dot_pair(energies: dict, height_nm, barrier_nm=7.0, hole_gap_factor=0.5, *, k_p=0.85, p_width=1.15, eps_r=12.5,
             m_well=0.05, m_barrier=0.08, injector_U_factor=1.0) -> DotPair:
    """DotPair from the energies of SolvedDot.energies (meV); the injector is a dot of the same size [A].

    hole_gap_factor scales the solver's hole s-p splitting, because the level solver uses a light in-plane hole mass
    [A]. p_width is the width of a p hole relative to the s cloud in the hole part of V_eh [A].
    injector_U_factor scales the injector's charging energy U_inj against the optical dot's U_ee (above 1: a smaller
    injector). The injector's s-p gap, V_ee, V_eh and the tunnel coupling stay those of equal dots: a smaller injector
    also has a larger s-p gap and slightly larger V_ee, V_eh; left out [A].
    """
    missing = [k for k in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e") if k not in energies]
    if missing:
        raise ValueError(f"energies lacks {', '.join(missing)}")
    sc._positive("barrier_nm", barrier_nm)
    sc._positive("hole_gap_factor", hole_gap_factor)
    sc._nonneg("k_p", k_p)
    sc._positive("p_width", p_width)
    sc._positive("injector_U_factor", injector_U_factor)
    l = lateral_width_nm(energies["U_ee"], height_nm, eps_r)
    d = height_nm + barrier_nm
    return DotPair(U_ee_meV=float(energies["U_ee"]), U_hh_meV=float(energies["U_hh"]),
                   U_eh_meV=float(energies["U_eh"]), hole_gap_meV=float(hole_gap_factor * energies["D_h"]),
                   U_inj_meV=float(injector_U_factor * energies["U_ee"]), inj_gap_meV=float(energies["D_e"]),
                   V_ee_meV=coulomb_meV(l, d, eps_r), V_eh_meV=coulomb_meV(p_width * l, d, eps_r),
                   tunnel_meV=tunnel_coupling_meV(height_nm, barrier_nm, energies["B_e"], m_well, m_barrier), k_p=k_p)


def _check_pair(pair):
    if not isinstance(pair, DotPair):
        raise ValueError(f"pair must be a DotPair, got {type(pair).__name__}")
    for name in ("U_ee_meV", "U_hh_meV", "U_eh_meV", "hole_gap_meV", "U_inj_meV", "inj_gap_meV", "V_ee_meV",
                 "V_eh_meV", "tunnel_meV", "k_p"):
        sc._nonneg(name, getattr(pair, name))
    if not pair.lock_meV > 0:
        raise ValueError(f"pair: lock_meV must be > 0, got {pair.lock_meV:.3g}")


# ------------------------------------------------------------------ Part B: charge numbers

def shell_numbers(U_meV, gap_meV, T_K, closed) -> np.ndarray:
    """Probability of 0..12 carriers in shells s, p, d (2, 4, 6 states at 0, gap, 2 gap) [DR].

    Energy = shell energies + U n (n - 1) / 2, grand canonical with the Fermi level that maximises P(closed).
    """
    sc._nonneg("U_meV", U_meV)
    sc._nonneg("gap_meV", gap_meV)
    sc._positive("T_K", T_K)
    if not isinstance(closed, (int, np.integer)) or not 0 < closed < _NMAX:
        raise ValueError(f"closed must be an integer from 1 to {_NMAX - 1}, got {closed!r}")
    kT = KB_MEV * T_K
    logz = np.full(_NMAX + 1, -np.inf)                  # canonical sum over the fillings, without U
    logz[0] = 0.0
    for shell, states in enumerate(_SHELL_STATES):
        for _ in range(states):
            logz[1:] = np.logaddexp(logz[1:], logz[:-1] - shell * gap_meV / kT)
    n = np.arange(_NMAX + 1)
    a = logz - U_meV * n * (n - 1) / 2.0 / kT

    def prob(mu):
        x = a + mu * n
        p = np.exp(x - x.max())
        return p / p.sum()

    # P(closed) is largest where the mean number equals closed; mu is in units of k_B T
    span = (U_meV * _NMAX + 3.0 * gap_meV) / kT + 50.0
    return prob(brentq(lambda mu: prob(mu) @ n - closed, -span, span, xtol=1e-12))


# ------------------------------------------------------------------ Part C: hop rates

@dataclass(frozen=True)
class HopRates:
    """R(x) on a grid in meV; rate(gain) times tunnel_meV^2 is the hop rate in 1/ps."""
    x_meV: np.ndarray
    r: np.ndarray
    T_K: float

    def rate(self, gain_meV):
        """R(gain) in 1/(ps meV^2), interpolated; the end values hold outside the table."""
        v = np.interp(gain_meV, self.x_meV, self.r)
        return float(v) if np.ndim(v) == 0 else v


# Froehlich constants [E: recalled values, to be checked]; modes are (energy meV, share of the region's lam).
# The dot takes In0.53Ga0.47As values (InAs-like and GaAs-like LO).
LO_INP = dict(eps_inf=9.61, eps_0=12.5, modes=((42.8, 1.0),))
LO_DOT = dict(eps_inf=11.6, eps_0=13.9, modes=((29.0, 0.35), (33.3, 0.65)))


@dataclass(frozen=True)
class LOMode:
    """One LO mode of the hop: energy, Huang-Rhys factor and lifetime."""
    energy_meV: float
    huang_rhys: float
    lifetime_ps: float = 3.0        # [A]


@lru_cache(maxsize=16)
def _field(length_nm, height_nm, diameter_nm, barrier_nm):
    """(W, share inside the dots): field energy of rho_B - rho_A in units C_vac / nm, homogeneous dielectric.

    Gaussians of density exp(-r^2 / l^2), vertical cos^2 of height h, centres h + barrier apart; grid in (r, z).
    """
    q = (np.arange(400) + 0.5) * 4.0 / 400
    r = (np.arange(240) + 0.5) * 60.0 / 240
    z = -60.0 + (np.arange(960) + 0.5) * 120.0 / 960
    dq, dr, dz = q[1] - q[0], r[1] - r[0], z[1] - z[0]
    zc = 0.5 * (height_nm + barrier_nm)
    u = (np.arange(24) + 0.5) / 24 - 0.5
    wu = np.cos(np.pi * u) ** 2
    wu /= wu.sum()
    P, Pz = np.zeros((q.size, z.size)), np.zeros((q.size, z.size))
    for sign, centre in ((1.0, zc), (-1.0, -zc)):
        for ui, wi in zip(u, wu):
            x = z - centre - ui * height_nm
            e = np.exp(-np.outer(q, np.abs(x)))
            P += sign * wi * e
            Pz += sign * wi * e * np.sign(x)
    kernel = dq * q * np.exp(-q * q * length_nm**2 / 4.0)
    Er = (j1(np.outer(r, q)) * kernel) @ P
    Ez = (j0(np.outer(r, q)) * kernel) @ Pz
    W = (Er**2 + Ez**2) / (8.0 * np.pi) * 2.0 * np.pi * r[:, None] * dr * dz
    inside = (r[:, None] < 0.5 * diameter_nm) & ((np.abs(z - zc) < 0.5 * height_nm)
                                                 | (np.abs(z + zc) < 0.5 * height_nm))[None]
    return float(W.sum()), float(W[inside].sum() / W.sum())


def field_energy(length_nm, height_nm, diameter_nm, barrier_nm=7.0, eps_r=12.5):
    """(energy_meV, share inside the dots) of the field of rho_B - rho_A at the dielectric constant eps_r [DR].

    The energy equals U_ee - V_ee of the same charges.
    """
    for name, v in (("length_nm", length_nm), ("height_nm", height_nm), ("diameter_nm", diameter_nm),
                    ("barrier_nm", barrier_nm), ("eps_r", eps_r)):
        sc._positive(name, v)
    W, share = _field(float(length_nm), float(height_nm), float(diameter_nm), float(barrier_nm))
    return _COULOMB / eps_r * W, share


def lo_modes(length_nm, height_nm, diameter_nm, barrier_nm=7.0, *, dot=LO_DOT, barrier=LO_INP,
             lifetime_ps=3.0) -> tuple:
    """The LOModes of a hop between two dots of this size: the dot's modes, then the barrier's [DR]."""
    sc._positive("lifetime_ps", lifetime_ps)
    vacuum, share = field_energy(length_nm, height_nm, diameter_nm, barrier_nm, eps_r=1.0)
    out = []
    for name, m, part in (("dot", dot, share), ("barrier", barrier, 1.0 - share)):
        sc._positive(f"{name} eps_inf", m["eps_inf"])
        sc._positive(f"{name} eps_0", m["eps_0"])
        lam = vacuum * part * (1.0 / m["eps_inf"] - 1.0 / m["eps_0"])
        sc._nonneg(f"{name} eps_0 - eps_inf", lam)
        out += [LOMode(float(hw), float(lam * a / hw), float(lifetime_ps)) for hw, a in m["modes"]]
    return tuple(out)


def _lo_density(w, modes):
    """J_LO on the frequency grid w (uniform, first point dw / 2) [1/ps]."""
    J = np.zeros_like(w)
    dw = w[1] - w[0]
    for m in modes:
        if not isinstance(m, LOMode):
            raise ValueError(f"lo_modes must be LOMode entries, got {type(m).__name__}")
        sc._positive("lo_modes energy_meV", m.energy_meV)
        sc._nonneg("lo_modes huang_rhys", m.huang_rhys)
        sc._positive("lo_modes lifetime_ps", m.lifetime_ps)
        w0 = m.energy_meV / HBAR_MEV
        sigma = 1.0 / m.lifetime_ps / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        if sigma > 2.0 * dw:
            near = np.abs(w - w0) <= 6.0 * sigma
            p = np.exp(-0.5 * ((w[near] - w0) / sigma) ** 2)
        else:                                           # narrower than the grid: two points with the right mean
            i = int(np.searchsorted(w, w0)) - 1
            near = [i, i + 1]
            a = (w0 - w[i]) / dw
            p = np.array([1.0 - a, a])
        J[near] += m.huang_rhys * w[near] ** 2 * p / (p.sum() * dw)
    return J


def hop_rates(ph, T_K, width_ueV, extra_width_meV=0.6, cutoff_meV=5.0, phonon_factor=2.0,
              extra_density=None, lo_modes=None) -> HopRates:
    """Hop rates of one electron from the phonon line shape [DR, golden rule]; ph = None means no phonons.

    J = phonon_factor J_card + ohmic J of the full width width_ueV + 1000 extra_width_meV. The factor 2 stands for two
    dots coupled to the lattice without interference [A]; the extra 0.6 meV is the width of the injector level [A].
    extra_density = (E_meV, J_per_ps) is added to J (see hole_layer.hop_noise): linear between the points and down to
    zero at E = 0, zero beyond the last point.
    lo_modes is a sequence of LOMode (see the function lo_modes): the polar optical phonons of the hop.
    """
    sc._positive("T_K", T_K)
    sc._nonneg("width_ueV", width_ueV)
    sc._nonneg("extra_width_meV", extra_width_meV)
    sc._positive("cutoff_meV", cutoff_meV)
    sc._nonneg("phonon_factor", phonon_factor)
    if extra_density is not None:
        E_x, J_x = (np.asarray(a, dtype=float) for a in extra_density)
        sc._nonneg("extra_density", E_x)
        sc._nonneg("extra_density", J_x)
        if E_x.ndim != 1 or E_x.shape != J_x.shape or E_x.size < 1 or not (np.diff(np.r_[0.0, E_x]) > 0).all():
            raise ValueError("extra_density must be (E_meV, J_per_ps): equal length, E_meV positive and increasing")
    width = width_ueV + 1000.0 * extra_width_meV
    if width == 0 and (ph is None or phonon_factor == 0):
        raise ValueError("width_ueV and extra_width_meV are both zero and there are no phonons: the line is a delta")

    # midpoint frequencies (k + 1/2) dw with dw dt = 2 pi / M, so both cosine and sine transforms are one FFT
    M, dt = _RATE_NT, _RATE_DT
    dw = 2.0 * np.pi / (M * dt)
    w = (np.arange(M // 2) + 0.5) * dw
    J = sc.linewidth_spectral_density(w, T_K, width, cutoff_meV)
    if ph is not None:
        J = J + phonon_factor * qd_gf.spectral_density(HBAR_MEV * w, ph) / HBAR_MEV
    if extra_density is not None:
        J = J + np.interp(HBAR_MEV * w, np.r_[0.0, E_x], np.r_[0.0, J_x], right=0.0)
    if lo_modes is not None:
        J = J + _lo_density(w, lo_modes)
    f = J / w**2 * dw
    coth = 1.0 / np.tanh(HBAR * w / (2.0 * KB * T_K))
    span = _RATE_T                                      # ps; a line below 0.46 meV needs longer to decay to 1e-9
    if width > 0:
        span = max(span, min(2000.0 * HBAR_MEV * np.log(1e9) / width, 0.95 * M * dt))
    nt = int(round(span / dt)) + 1
    t = np.arange(nt) * dt
    half = np.exp(1j * np.pi * np.arange(nt) / M)

    def transform(a):                                   # sum_k a_k exp(i w_k t)
        return half * (np.fft.ifft(a, M) * M)[:nt]

    fc = f * coth
    G = fc.sum() - transform(fc).real + 1j * transform(f).imag
    g = np.exp(-G)
    g[0] *= 0.5                                         # trapezoid
    g[-1] *= 0.5
    spec = np.fft.ifft(g, M) * M * dt                   # at x = 2 pi hbar m / (M dt)
    R = 2.0 / HBAR_MEV**2 * np.fft.fftshift(spec).real
    x = 2.0 * np.pi * HBAR_MEV / (M * dt) * (np.arange(M) - M // 2)
    keep = slice(np.searchsorted(x, -_RATE_X) - 1, np.searchsorted(x, _RATE_X) + 1)
    x, R = x[keep].copy(), np.clip(R[keep], 0.0, None)
    for a in (x, R):
        a.setflags(write=False)
    return HopRates(x, R, float(T_K))


# ------------------------------------------------------------------ Part D: clock and counting

@dataclass(frozen=True)
class Clock:
    """The injector level E(t): steps of hold_ps (highest first), then off_meV; the optical line shift and output
    opening follow the last step."""
    levels_meV: tuple
    hold_ps: float = 45.0
    off_meV: float = -60.0           # E after the steps
    shift_meV: float = 10.0          # optical line after the steps, relative to the cavity
    shift_ps: float = 20.0
    open_delay_ps: float = 5.0       # after the last step
    open_rise_ps: float = 50.0


def _check_clock(clock):
    if not isinstance(clock, Clock):
        raise ValueError(f"clock must be a Clock, got {type(clock).__name__}")
    if len(clock.levels_meV) == 0:
        raise ValueError("levels_meV must not be empty")
    sc._finite("levels_meV", clock.levels_meV)
    sc._positive("hold_ps", clock.hold_ps)
    sc._finite("off_meV", clock.off_meV)
    sc._finite("shift_meV", clock.shift_meV)
    for name in ("shift_ps", "open_delay_ps", "open_rise_ps"):
        sc._nonneg(name, getattr(clock, name))


def staircase(pair, steps=3, electrons=2) -> tuple:
    """Levels of a staircase with 1, 3 or 5 steps, highest first. electrons is the number the injector starts with:
    with one (see emptied_injector) its level lies per_electron_meV lower, so every level is that much higher."""
    _check_pair(pair)
    h, e = pair.per_hole_meV, pair.per_electron_meV
    table = {1: (0.0,), 3: (h, 0.0, -h), 5: (h + e, e, 0.0, -e, -e - h)}
    if steps not in table:
        raise ValueError(f"steps must be 1, 3 or 5, got {steps!r}")
    if electrons not in (1, 2):
        raise ValueError(f"electrons must be 1 or 2, got {electrons!r}")
    return table[steps] if electrons == 2 else tuple(x + e for x in table[steps])


def _gain(pair, E, nA, nB, N):
    return (E + pair.U_inj_meV * (nA - 2) - pair.U_ee_meV * nB - pair.V_ee_meV * (nA - 2 - nB)
            + pair.per_hole_meV * (N - 6))


def _distribution(name, p):
    p = np.asarray(p, dtype=float)
    sc._nonneg(name, p)
    if p.ndim != 1 or p.size < 1 or p.size > _NMAX + 1 or not p.sum() > 0:
        raise ValueError(f"{name} must be the probabilities of 0, 1, 2, ... carriers (at most {_NMAX + 1} values)")
    out = np.zeros(_NMAX + 1)
    out[:p.size] = p
    return out


@dataclass(frozen=True)
class Counting:
    """Photons per cycle of the classical clock; electrons still in B at the end count as photons."""
    p0: float
    p1: float
    p2: float
    g2: float
    mean_photon_time_ps: float


def emptied_injector(pair, rates, residue=3e-3, edge_meV=None):
    """(p_electrons, ratio): the injector filled with two electrons and emptied to one through a drain level [DR].

    The drain level is aligned with the second electron; the first one lies U_inj lower and needs that energy from
    phonons. The drain feeds an empty contact, so nothing comes back [A]. rates are those of the drain hop: the line
    shape of the hop to the optical dot, without the noise of the hole layer (it is far away) [A]. With
    ratio r = 2 R(0) / R(-U_inj), p2 = residue (this sets the emptying time) and x = -ln(residue) / r,

        p1 = r / (r - 1) (exp(-x) - p2),  p0 = 1 - p1 - p2

    With edge_meV the drain is the band (constant density of states) of a well whose edge lies edge_meV above the
    first electron and U_inj - edge_meV below the second, so r = 2 A(U_inj - edge_meV) / A(-edge_meV) with A(x) the
    integral of R up to x [DR]; the well must be empty (Fermi level far below the edge), a design on paper [A].

    p_electrons has the format of shell_numbers.
    """
    _check_pair(pair)
    if not isinstance(rates, HopRates):
        raise ValueError(f"rates must be a HopRates, got {type(rates).__name__}")
    sc._positive("U_inj_meV", pair.U_inj_meV)
    sc._finite("residue", residue)
    if not 1e-9 <= residue <= 0.5:
        raise ValueError(f"residue must be from 1e-9 to 0.5, got {residue!r}")
    if edge_meV is None:
        up, down = rates.rate(-pair.U_inj_meV), 2.0 * rates.rate(0.0)
    else:
        sc._finite("edge_meV", edge_meV)
        if not 0.0 < edge_meV < pair.U_inj_meV:
            raise ValueError(f"edge_meV must lie between 0 and U_inj_meV = {pair.U_inj_meV:.3g}, got {edge_meV!r}")
        x, r = rates.x_meV, rates.r
        area = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(x))])
        up, down = np.interp(-edge_meV, x, area), 2.0 * np.interp(pair.U_inj_meV - edge_meV, x, area)
    ratio = down / up if up > 0 else float("inf")
    if not ratio > 1:
        raise ValueError(f"rates give a ratio r = {ratio:.3g} <= 1: the drain does not tell the two electrons apart")
    p = np.zeros(_NMAX + 1)
    p[2] = residue
    p[1] = 1.0 - residue if np.isinf(ratio) else ratio / (ratio - 1.0) * (residue ** (1.0 / ratio) - residue)
    p[0] = 1.0 - p[1] - p[2]
    return p, float(ratio)


@dataclass(frozen=True)
class HoleContact:
    """Always-on tunnel contact between the optical dot and a hole reservoir with a constant density of states [A].

    Hole energies count from the sixth-hole level [meV]. The level of hole number M (from M - 1 to M holes) is
    E_M = -(6 - M) U_hh for M = 3..6 and hole_gap + (M - 6) U_hh for M >= 7; electrons shift all of them by
    s = -k_p U_eh nB - V_eh (nA - 2). With f_M = 1 / (1 + exp((E_M + s - mu) / kT)) [DR]

        M - 1 -> M: places f_M / tau,       places = 7 - M (M <= 6), 13 - M (M = 7..10)
        M -> M - 1: holes (1 - f_M) / tau,  holes = M - 2 (M = 3..6), M - 6 (M >= 7)

    The two s holes are not exchanged [A]. The shift of the contact level with the injector's voltage is left out.
    """
    tau_ps: float = 10.0                # one hole through one empty place, or out into an empty reservoir state
    fermi_meV: float | None = None      # mu above the sixth-hole level; None = middle_meV for two electrons


def _check_contact(contact):
    if not isinstance(contact, HoleContact):
        raise ValueError(f"hole_contact must be a HoleContact, got {type(contact).__name__}")
    sc._positive("tau_ps", contact.tau_ps)
    if contact.fermi_meV is not None:
        sc._finite("fermi_meV", contact.fermi_meV)


def middle_meV(pair, electrons=2) -> float:
    """Reservoir Fermi level in the middle of the six-hole plateau, two electrons in the injector (or one) [DR]."""
    _check_pair(pair)
    if electrons not in (1, 2):
        raise ValueError(f"electrons must be 1 or 2, got {electrons!r}")
    mu = 0.5 * (pair.U_hh_meV + pair.hole_gap_meV - pair.per_hole_meV)
    return mu + (pair.V_eh_meV if electrons == 1 else 0.0)


def _hole_level(pair, M):
    return -(6 - M) * pair.U_hh_meV if M <= 6 else pair.hole_gap_meV + (M - 6) * pair.U_hh_meV


def _hole_jumps(pair, contact, T_K, nA, nB):
    """[(N from, N to, rate in 1/ps)] of the contact at nA and nB electrons."""
    mu = middle_meV(pair) if contact.fermi_meV is None else contact.fermi_meV
    s = -pair.k_p * pair.U_eh_meV * nB - pair.V_eh_meV * (nA - 2)
    out = []
    for M in range(3, 2 + _NN):
        x = (_hole_level(pair, M) + s - mu) / (KB_MEV * T_K)
        places, holes = (7 - M, M - 2) if M <= 6 else (13 - M, M - 6)
        if places:
            out.append((M - 1, M, places * expit(-x) / contact.tau_ps))
        out.append((M, M - 1, holes * expit(x) / contact.tau_ps))
    return out


def contact_holes(pair, contact, T_K, electrons=2) -> np.ndarray:
    """Equilibrium hole numbers with the contact before the steps (nA = electrons, nB = 0), in the format of
    shell_numbers: P(N) ~ g(N) exp(-(sum_{M=3..N} (E_M + s) - (N - 2) mu) / kT), N = 2..10 [DR]. A fermi_meV of
    None is middle_meV for this number of electrons."""
    _check_pair(pair)
    _check_contact(contact)
    sc._positive("T_K", T_K)
    mu = middle_meV(pair, electrons) if contact.fermi_meV is None else contact.fermi_meV
    s = -pair.V_eh_meV * (electrons - 2)
    N = np.arange(2, 2 + _NN)
    energy = np.concatenate([[0.0], np.cumsum([_hole_level(pair, M) + s - mu for M in N[1:]])])
    g = np.array([comb(4, n - 2) if n <= 6 else comb(6, n - 6) for n in N], dtype=float)
    a = np.log(g) - energy / (KB_MEV * T_K)
    p = np.zeros(_NMAX + 1)
    p[N] = np.exp(a - a.max())
    return p / p.sum()


def _start(p_electrons, p_holes, hole_contact):
    """Start of count and arrivals: nB = 0, no photons, nA 0..4 and N 3..9 (with a contact 2..10) independent."""
    pe = _distribution("p_electrons", p_electrons)[:5]
    lo, hi = (3, 10) if hole_contact is None else (2, 2 + _NN)
    ph_ = _distribution("p_holes", p_holes)[lo:hi]
    if not (pe.sum() > 0 and ph_.sum() > 0):
        raise ValueError("p_electrons needs weight on 0..4 and p_holes on 3..9")
    start = np.zeros((_NA, _NB, _NN, _PHOTON_STATES))
    start[:5, 0, lo - 2:hi - 2, 0] = np.outer(pe / pe.sum(), ph_ / ph_.sum())
    return start


def _generator(pair, rates, E, photon_ps, hole_contact_ps, hole_contact=None):
    index = lambda a, b, n, ph: ((a * _NB + b) * _NN + (n - 2)) * _PHOTON_STATES + ph
    size = _NA * _NB * _NN * _PHOTON_STATES
    L = np.zeros((size, size))
    t2 = pair.tunnel_meV**2

    def jump(i, j, rate):
        L[j, i] += rate
        L[i, i] -= rate

    for a in range(_NA):
        for b in range(_NB):
            for n in range(2, 2 + _NN):
                for ph in range(_PHOTON_STATES):
                    i = index(a, b, n, ph)
                    if a >= 1 and b <= 1:
                        m = min(a, 2) if b == 0 else 1
                        jump(i, index(a - 1, b + 1, n, ph), m * t2 * rates.rate(_gain(pair, E, a, b, n)))
                    if b >= 1 and a <= 4:
                        m = b if a == 0 else 1
                        jump(i, index(a + 1, b - 1, n, ph),
                             m * t2 * rates.rate(-_gain(pair, E, a + 1, b - 1, n)))
                    if b >= 1 and n >= 3 and ph <= 1:
                        jump(i, index(a, b - 1, n - 1, ph + 1), b / photon_ps)
                    if hole_contact_ps is not None and n < 6:
                        jump(i, index(a, b, n + 1, ph), (6 - n) / hole_contact_ps)
    if hole_contact is not None:
        for a in range(_NA):
            for b in range(_NB):
                for n, m, rate in _hole_jumps(pair, hole_contact, rates.T_K, a, b):
                    for ph in range(_PHOTON_STATES):
                        jump(index(a, b, n, ph), index(a, b, m, ph), rate)
    return L


def count(pair, rates, clock, p_electrons, p_holes, *, photon_ps=5.0, hole_contact_ps=None,
          hole_contact=None) -> Counting:
    """Classical master equation on (nA 0..5, nB 0..2, N 2..10, photons 0..2) over the steps and 20 ps at off_meV.

    Start: nB = 0, no photons, nA (0..4) and N (3..9) independent with the given distributions. With hole_contact (a
    HoleContact, at rates.T_K) holes go both ways all the time and N may start from 2 to 10.
    """
    _check_pair(pair)
    _check_clock(clock)
    if not isinstance(rates, HopRates):
        raise ValueError(f"rates must be a HopRates, got {type(rates).__name__}")
    sc._positive("photon_ps", photon_ps)
    if hole_contact_ps is not None:
        sc._positive("hole_contact_ps", hole_contact_ps)
    if hole_contact is not None:
        _check_contact(hole_contact)
        if hole_contact_ps is not None:
            raise ValueError("give hole_contact or hole_contact_ps, not both")
    start = _start(p_electrons, p_holes, hole_contact)
    nphot = np.broadcast_to(np.arange(_PHOTON_STATES), start.shape).ravel()
    size = start.size

    # one extra row integrates the mean photon number, for the mean emission time
    p = np.concatenate([start.ravel(), [0.0]])
    cache = {}
    segments = [(float(E), clock.hold_ps) for E in clock.levels_meV] + [(float(clock.off_meV), 20.0)]
    for E, span in segments:
        if (E, span) not in cache:
            A = np.zeros((size + 1, size + 1))
            A[:size, :size] = _generator(pair, rates, E, photon_ps, hole_contact_ps, hole_contact)
            A[size, :size] = nphot
            cache[E, span] = expm(A * span)
        p = cache[E, span] @ p
    state = p[:size]
    total_t = sum(span for _, span in segments)
    n_end = float(nphot @ state)
    mean_t = total_t - p[size] / n_end if n_end > 0 else float("nan")

    nB = np.broadcast_to(np.arange(_NB)[None, :, None, None], start.shape).ravel()
    k = np.minimum(nphot + nB, 2)
    p0, p1, p2 = (float(state[k == i].sum()) for i in range(3))
    mean = p1 + 2.0 * p2
    g2 = 2.0 * p2 / mean**2 if mean > 0 else float("nan")
    return Counting(p0, p1, p2, float(g2), float(mean_t))


def arrivals(pair, rates, clock, p_electrons, p_holes, *, photon_ps=5.0, dt_ps=0.4, hole_contact=None):
    """(t_ps, prob): probability per time step of the FIRST photon-making event, by the hole number before it.

    Same generator, start and segments as count (hole_contact as there; no hole_contact_ps). t_ps are the step
    midpoints; a segment is cut into round(span / dt_ps) equal steps. prob[time, N] sums to 1 - p0 of count minus the
    probability that an electron still sits in B at the end without having made a photon.
    """
    _check_pair(pair)
    _check_clock(clock)
    if not isinstance(rates, HopRates):
        raise ValueError(f"rates must be a HopRates, got {type(rates).__name__}")
    sc._positive("photon_ps", photon_ps)
    sc._positive("dt_ps", dt_ps)
    if hole_contact is not None:
        _check_contact(hole_contact)
    start = _start(p_electrons, p_holes, hole_contact)
    size = start.size
    a, nB, n, q = (x.ravel() for x in np.indices(start.shape))
    first = (q == 0) & (nB >= 1) & (n >= 1)             # index n is hole number N = n + 2; an emission needs N >= 3
    flux = np.zeros((_NN, size))                        # one extra row per hole number integrates its events
    flux[n[first], np.nonzero(first)[0]] = nB[first] / photon_ps

    p = np.concatenate([start.ravel(), np.zeros(_NN)])
    t, out, cache, t0 = [], [], {}, 0.0
    for E, span in [(float(E), clock.hold_ps) for E in clock.levels_meV] + [(float(clock.off_meV), 20.0)]:
        steps = max(1, int(round(span / dt_ps)))
        h = span / steps
        if (E, span) not in cache:
            A = np.zeros((size + _NN, size + _NN))
            A[:size, :size] = _generator(pair, rates, E, photon_ps, None, hole_contact)
            A[size:, :size] = flux
            cache[E, span] = expm(A * h)
        U = cache[E, span]
        for k in range(steps):
            p[size:] = 0.0
            p = U @ p
            out.append(p[size:].copy())
            t.append(t0 + (k + 0.5) * h)
        t0 += span
    prob = np.zeros((len(t), _NMAX + 1))
    prob[:, 2:2 + _NN] = out
    return np.array(t), prob


# ------------------------------------------------------------------ Part E: the cycle with exact phonons

@dataclass(frozen=True)
class SourceResult:
    """Per clock cycle. Probabilities and time traces are mixture sums over the starts used (weight x value), so
    photons + lost_inside + lost_electron + not_injected + left_at_end = p_loaded. level_meV is the gain of the first
    hop averaged over the starts used. starts holds (nA, N, weight, photons of that start)."""
    overlap: float
    photons: float
    p_loaded: float
    stored_at_open: float
    lost_inside: float
    lost_electron: float
    not_injected: float
    left_at_end: float
    t_ps: np.ndarray
    p_photon: np.ndarray
    p_electron: np.ndarray
    flux_per_ps: np.ndarray
    kappa_out_ueV: np.ndarray
    level_meV: np.ndarray
    starts: tuple
    cycle_ps: float
    notes: tuple


def _propagators(cycle, rows, shift):
    """Half-step propagators. rows = (D, kappa_out, h_in, h_out, b); returns the 6x6 of the density matrix and the
    3x3 of O = a rho, in the component order of oneway_cavity with S appended."""
    D, kappa, h_in, h_out, b = rows.T
    r = cycle.r
    n = len(rows)
    iG = 1j * cycle.g_ueV * cycle.polarisation_factor / HBAR
    Gam = cycle.gamma_loss_ueV / HBAR
    kap = (kappa + cycle.kappa_int_ueV) / HBAR
    delta = (D + shift) / HBAR
    VV, VE, EV, EE, FF = ow._VV, ow._VE, ow._EV, ow._EE, ow._FF

    L = np.zeros((n, 6, 6), complex)
    L[:, _SS, _SS] = -h_in
    L[:, _SS, EE] = h_out
    L[:, EE, _SS] = h_in
    L[:, EE, EE] = -Gam - h_out
    L[:, EE, EV], L[:, EE, VE] = iG, -iG
    L[:, EV, EV] = -1j * delta - (Gam + kap + h_out) / 2.0 - r / 2.0
    L[:, EV, EE], L[:, EV, VV] = iG, -iG
    L[:, VE, VE] = 1j * delta - (Gam + kap + h_out) / 2.0 - r / 2.0
    L[:, VE, EE], L[:, VE, VV] = -iG, iG
    L[:, VV, VV] = -(kap + r)
    L[:, VV, FF] = r * b
    L[:, VV, VE], L[:, VV, EV] = iG, -iG
    L[:, FF, VV] = r
    L[:, FF, FF] = -(kap + r * b)

    A = np.zeros((n, 3, 3), complex)
    A[:, 0, 0] = 1j * delta - (Gam + h_out) / 2.0 - r / 2.0
    A[:, 0, 1] = A[:, 1, 0] = iG
    A[:, 1, 1] = -kap / 2.0 - r
    A[:, 1, 2] = r * b
    A[:, 2, 1] = r
    A[:, 2, 2] = -kap / 2.0 - r * b
    return expm(L * cycle.dt / 2.0), expm(A * cycle.dt / 2.0)


@dataclass(frozen=True)
class _Constants:
    g_ueV: float
    polarisation_factor: float
    gamma_loss_ueV: float
    kappa_int_ueV: float
    r: float
    dt: float


def _unique_rows(a):
    """np.unique over the rows of a (S, N, k) array: (unique rows, (S, N) index)."""
    u, inv = np.unique(a.reshape(-1, a.shape[-1]), axis=0, return_inverse=True)
    return u, inv.reshape(a.shape[:2])


def _root(H):
    """Square root factor L with L L^dag = H for a positive matrix."""
    w, v = np.linalg.eigh(0.5 * (H + H.conj().T))
    return v * np.sqrt(np.clip(w, 0.0, None))


def _reduce_bath(bath, gram):
    """Balanced truncation of the process tensor [A: numerical]: (A0, A1, vr, T, Ti) with A = Ti q^T T.

    gram is the Gram matrix of the forward bath vectors of the run. Both Gram matrices are widened by further free
    steps of the two tensors that O = a rho meets, q[0] and q[1].
    """
    A0, A1 = bath.q[0].T, bath.q[1].T
    P = gram / np.trace(gram).real
    W = np.outer(bath.vr.conj(), bath.vr)
    W /= np.trace(W).real
    P_sum, W_sum = P.copy(), W.copy()
    for _ in range(80):
        P = 0.5 * (A0 @ P @ A0.conj().T + A1 @ P @ A1.conj().T)
        W = 0.5 * (A0.conj().T @ W @ A0 + A1.conj().T @ W @ A1)
        P_sum += P / 4.0
        W_sum += W / 4.0
    Lp, Lw = _root(P_sum), _root(W_sum)
    U, s, Vh = np.linalg.svd(Lw.conj().T @ Lp)
    keep = max(1, int((s > _HSV_TOL * s[0]).sum()))
    scale = 1.0 / np.sqrt(s[:keep])
    T = (Lp @ Vh[:keep].conj().T) * scale
    Ti = scale[:, None] * (U[:, :keep].conj().T @ Lw.conj().T)
    return Ti @ A0 @ T, Ti @ A1 @ T, bath.vr @ T, T, Ti


def _mixture_overlap(A0, A1, vr, E, weights, m_half, index):
    """2 int dt int_{t' > t} dt' w(t) w(t') |sum_s G1_s(t', t)|^2 by backward recursion.

    E[s, n] is weight_s x O of start s at node n, shape (3, r). m_half[index[s, n]] is the half-step propagator of
    start s in step n. Starts whose propagators agree in every later step share a class (their O add up), and Q has
    one block of size 3 r for each pair of classes i <= j. Classes only split when the recursion goes back in time.
    """
    S, nodes = E.shape[0], E.shape[1]
    r = vr.size
    N = nodes - 1
    A0h, A1h = A0.conj().T, A1.conj().T
    c = np.concatenate([np.zeros(r), vr, vr])
    cc = np.outer(c.conj(), c)
    cc9 = cc.reshape(3, r, 3, r).transpose(0, 2, 1, 3)          # (component, component, r, r)

    cls = np.zeros(S, int)
    pi = pj = np.zeros(1, int)
    Q = (cc9 * weights[N])[None]
    member = np.ones((1, S))
    e = (member @ E[:, N].reshape(S, -1))
    total = weights[N] * np.real(e[0].conj() @ (cc * (weights[N] / 2.0)) @ e[0])
    K = 1
    last = None
    for n in range(N - 1, -1, -1):
        u = index[:, n]
        if last is None or not np.array_equal(u, last):
            last = u
            keys = np.stack([cls, u], axis=1)
            uniq, new = np.unique(keys, axis=0, return_inverse=True)
            new = new.reshape(-1)
            parent, step = uniq[:, 0], uniq[:, 1]
            K_new = len(uniq)
            ni, nj = np.triu_indices(K_new)
            where = np.zeros((K, K), int)
            where[pi, pj] = np.arange(len(pi))
            oi, oj = parent[ni], parent[nj]
            old = where[np.minimum(oi, oj), np.maximum(oi, oj)]       # block of each new pair among the old ones
            flip = oi > oj
            if flip.any() or not np.array_equal(old, np.arange(len(pi))):
                Q = Q[old]
                Q[flip] = Q[flip].conj().transpose(0, 2, 1, 4, 3)     # Q_ji = Q_ij^dag
            cls, K, pi, pj = new, K_new, ni, nj
            member = np.zeros((K, S))
            member[cls, np.arange(S)] = 1.0
            m = m_half[step]
            # (a', b') <- sum_ab conj(m_i[a, a']) m_j[b, b'] (a, b)
            mix = np.einsum("pac,pbd->pcdab", m[pi].conj(), m[pj]).reshape(len(pi), 9, 9)
            mult = np.where(pi == pj, 1.0, 2.0)
        P = len(pi)
        Q = (mix @ Q.reshape(P, 9, r * r)).reshape(P, 3, 3, r, r)
        H = np.empty_like(Q)
        H[:, 0] = A1h @ Q[:, 0]
        H[:, 1:] = A0h @ Q[:, 1:]
        Q[:, :, 0] = H[:, :, 0] @ A1
        Q[:, :, 1:] = H[:, :, 1:] @ A0
        Q = (mix @ Q.reshape(P, 9, r * r)).reshape(P, 3, 3, r, r)

        e = (member @ E[:, n].reshape(S, -1)).reshape(K, 3, r)
        Qe = (Q.transpose(0, 1, 3, 2, 4).reshape(P, 3 * r, 3 * r) @ e[pj].reshape(P, 3 * r, 1))[:, :, 0]
        ei = e[pi].reshape(P, 3 * r)
        Qe += (e[pj].reshape(P, 3 * r) @ cc.T) * (weights[n] / 2.0)
        total += weights[n] * float(mult @ np.einsum("pk,pk->p", ei.conj(), Qe).real)
        Q += cc9 * weights[n]
    return 2.0 * total


def run_source(bath, pair, rates, clock, cavity, refill_ps=5.0, *, p_electrons, p_holes, exact_mixture=False,
               weight_min=4e-3, line_per_hole_meV=0.0, want_overlap=True, close_ps=0.0,
               fixed_window=False) -> SourceResult:
    """One clock cycle with exact phonons, mixed over the starting charge numbers (nA 1..4, N 4..8).

    cavity is an oneway_cavity.Cycle that supplies only g_ueV, kappa_out_ueV, kappa_int_ueV, kappa_closed_ueV,
    gamma_loss_ueV, polarisation_factor and tail_ps: the times come from clock, and the loading, shift and opening
    fields of the Cycle must keep their defaults. p_electrons and p_holes are probabilities of 0, 1, 2, ... carriers;
    a start is used when P(nA) P(N) >= weight_min. The line of the dot lies line_per_hole_meV (N - 6) from the cavity
    (the hole number stays, so this holds for the whole cycle) plus the clock's shift after the steps. With
    exact_mixture False only the most likely start gets a two-time function and overlap is its own.
    refill_ps is an assumption [A], see oneway_cavity.Refill for what has been measured; 20 ps instead of 5 costs
    about 0.1 photons per cycle, 50 ps about 0.25 (15 x 5 nm dot, 77 and 150 K) [DR].
    close_ps > 0: after the tail the output width falls linearly back to kappa_closed_ueV in close_ps (the level stays),
    and light, coherence and overlap are followed to the end of that; 0: the run ends with the output open.
    fixed_window True: the tail counts from the end of the opening ramp even if the line shift lasts longer, so the
    window ends on time and the shift is followed only as far as the run goes; False: the tail starts after both.
    """
    if not isinstance(bath, sc.Bath):
        raise ValueError(f"bath must be a swept_cavity.Bath, got {type(bath).__name__}")
    _check_pair(pair)
    _check_clock(clock)
    if not isinstance(rates, HopRates):
        raise ValueError(f"rates must be a HopRates, got {type(rates).__name__}")
    if not isinstance(cavity, ow.Cycle):
        raise ValueError(f"cavity must be an oneway_cavity.Cycle, got {type(cavity).__name__}")
    ow._check_cycle(cavity)
    default = ow.Cycle(g_ueV=0.0, kappa_out_ueV=0.0)
    for name in ("tau_load_ps", "detuning_meV", "shift_meV", "shift_at_ps", "shift_ps", "open_at_ps", "open_rise_ps"):
        if getattr(cavity, name) != getattr(default, name):
            raise ValueError(f"cavity.{name} must keep its default {getattr(default, name)}: the times come from clock")
    sc._positive("refill_ps", refill_ps)
    sc._nonneg("weight_min", weight_min)
    sc._nonneg("close_ps", close_ps)
    sc._finite("line_per_hole_meV", line_per_hole_meV)
    pe = _distribution("p_electrons", p_electrons)
    pn = _distribution("p_holes", p_holes)
    pe, pn = pe / pe.sum(), pn / pn.sum()
    pairs = [(nA, N, float(pe[nA] * pn[N])) for nA in range(1, 5) for N in range(4, 9)
             if pe[nA] * pn[N] >= weight_min and pe[nA] * pn[N] > 0]
    if not pairs:
        raise ValueError("weight_min leaves no start: lower it or check p_electrons and p_holes")
    S = len(pairs)
    weight = np.array([p[2] for p in pairs])
    dt = bath.dt_ps

    # time grid
    t_steps = len(clock.levels_meV) * clock.hold_ps
    opening = t_steps + clock.open_delay_ps
    tail = cavity.tail_ps
    if tail is None:
        tail = min(14.0 * HBAR / cavity.kappa_out_ueV, 1500.0) if cavity.kappa_out_ueV > 0 else 1500.0
    last = opening + clock.open_rise_ps if fixed_window else max(t_steps + clock.shift_ps, opening + clock.open_rise_ps)
    N = int(round((last + tail) / dt))
    n_window = N
    N += int(round(close_ps / dt))
    edges = np.arange(N + 1) * dt
    mid = edges[:-1] + dt / 2.0
    timed = replace(cavity, shift_at_ps=t_steps, shift_ps=clock.shift_ps, shift_meV=clock.shift_meV,
                    open_at_ps=opening, open_rise_ps=clock.open_rise_ps)
    kappa = ow._kappa_steps(timed, edges)
    if N > n_window:                                        # the output closes after the window
        fall = np.clip((mid[n_window:] - edges[n_window]) / close_ps, 0.0, 1.0)
        leak = cavity.kappa_closed_ueV
        kappa[n_window:] = leak + (kappa[n_window:] - leak) * (1.0 - fall)
    shift_meV = ow._detuning_meV(timed, mid)
    step = np.floor(mid / clock.hold_ps).astype(int)
    levels = np.asarray(clock.levels_meV, dtype=float)
    E_t = np.where(step < levels.size, levels[np.minimum(step, levels.size - 1)], clock.off_meV)

    # rates of every start in every step
    t2 = pair.tunnel_meV**2
    rows = np.empty((S, N, 5))
    gains = np.empty((S, N))
    for s, (nA, n_holes, _) in enumerate(pairs):
        gains[s] = _gain(pair, E_t, nA, 0, n_holes)
        refill = ow.Refill(time_ps=refill_ps, gap_meV=pair.hole_gap_meV, carriers=min(max(n_holes, 3), 6))
        rows[s, :, 0] = 1000.0 * (shift_meV + line_per_hole_meV * (n_holes - 6))
        rows[s, :, 1] = kappa
        rows[s, :, 2] = min(nA, 2) * t2 * rates.rate(gains[s])
        rows[s, :, 3] = t2 * rates.rate(-gains[s])
        rows[s, :, 4] = refill.ratio(bath.T_K)
    rows[:, :, 2:4] = np.round(rows[:, :, 2:4], _ROUND)
    const = _Constants(cavity.g_ueV, cavity.polarisation_factor, cavity.gamma_loss_ueV, cavity.kappa_int_ueV,
                       1.0 / refill_ps, dt)
    uniq, index = _unique_rows(rows)
    M_half = _propagators(const, uniq, bath.polaron_shift_ueV)[0]

    # forward: X is the density matrix of every start, (start, component, bath index)
    chi = bath.vl.size
    X = np.zeros((S, 6, chi), complex)
    X[:, _SS] = bath.vl
    tracked = list(range(S)) if exact_mixture else [int(np.argmax(weight))]
    O = np.zeros((len(tracked), N + 1, 3, chi), complex) if want_overlap else None
    pops = np.empty((N + 1, S, 6))
    gram = np.zeros((chi, chi), complex)

    def record(n):
        pops[n] = (X @ bath.vr).real
        if want_overlap:
            O[:, n] = X[tracked][:, [ow._VE, ow._VV, ow._FF]]

    record(0)
    for n in range(N):
        M = M_half[index[:, n]]
        x = M @ X
        for comp in range(6):
            X[:, comp] = x[:, comp] @ bath.q[_J[comp]]
        X = M @ X
        record(n + 1)
        if want_overlap and (n % 3 == 0 or n < 30):
            flat = (X * np.sqrt(weight)[:, None, None]).reshape(-1, chi)
            gram += flat.T @ flat.conj()

    p_e = pops[:, :, ow._EE]
    p_v = pops[:, :, ow._VV]
    p_ph = p_v + pops[:, :, ow._FF]
    out_w = sc._node_weights(kappa, dt)
    all_w = sc._node_weights(np.ones(N), dt)
    photons_s = out_w @ p_ph / HBAR
    photons = float(weight @ photons_s)
    lost_inside = float(weight @ (all_w @ p_ph)) * cavity.kappa_int_ueV / HBAR
    lost_electron = float(weight @ (all_w @ p_e)) * cavity.gamma_loss_ueV / HBAR
    not_injected = float(weight @ pops[-1, :, _SS])
    left = float(weight @ (p_e[-1] + p_ph[-1]))
    mix_e, mix_ph = p_e @ weight, p_ph @ weight

    overlap = float("nan")
    used = weight[tracked]
    norm = float(used @ photons_s[tracked])
    reduced = 0
    if want_overlap and norm > 0:
        A0, A1, vr, _, Ti = _reduce_bath(bath, gram)
        reduced = vr.size
        O_red = (O.reshape(-1, chi) @ Ti.T).reshape(len(tracked), N + 1, 3, reduced)
        O_red *= used[:, None, None, None]
        uniq3, index3 = _unique_rows(rows[tracked][:, :, [0, 1, 3, 4]])
        full = np.insert(uniq3, 2, 0.0, axis=1)                     # h_in does not act on O
        m_half = _propagators(const, full, bath.polaron_shift_ueV)[1]
        overlap = float(_mixture_overlap(A0, A1, vr, O_red, out_w, m_half, index3) / (norm * HBAR) ** 2)

    node_kappa = np.concatenate([kappa[:1], (kappa[1:] + kappa[:-1]) / 2.0, kappa[-1:]])
    E_nodes = np.concatenate([E_t[:1], E_t])
    offsets = np.array([_gain(pair, 0.0, nA, 0, n_holes) for nA, n_holes, _ in pairs])
    notes = []
    if cavity.g_ueV * dt / HBAR > 0.2:
        notes.append(f"g dt / hbar = {cavity.g_ueV * dt / HBAR:.2f} exceeds 0.2: reduce dt_ps")
    if bath.info["trace_error"] > 1e-3:
        notes.append(f"bath trace error {bath.info['trace_error']:.1e} exceeds 1e-3")
    if bath.info["coherence_error"] > 5e-3:
        notes.append(f"bath coherence error {bath.info['coherence_error']:.1e} exceeds 5e-3")
    if left > 0.01:
        notes.append(f"more than 1 % is left at the end of the tail (electron plus photon {left:.3f})")
    if reduced:
        notes.append(f"two-time function: {len(tracked)} start(s), bath reduced from chi {chi} to {reduced}")

    return SourceResult(
        overlap=overlap, photons=photons, p_loaded=float(weight.sum()),
        stored_at_open=float(np.interp(opening, edges, mix_ph)), lost_inside=lost_inside,
        lost_electron=lost_electron, not_injected=not_injected, left_at_end=left, t_ps=edges, p_photon=mix_ph,
        p_electron=mix_e, flux_per_ps=node_kappa * mix_ph / HBAR, kappa_out_ueV=node_kappa,
        level_meV=E_nodes + float(weight @ offsets) / float(weight.sum()),
        starts=tuple((nA, n_holes, w, float(p)) for (nA, n_holes, w), p in zip(pairs, photons_s)),
        cycle_ps=float(edges[-1]), notes=tuple(notes))
