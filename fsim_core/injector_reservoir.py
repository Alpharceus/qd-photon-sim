"""Refill of the injector dot of the one-way source from its electron well (the reservoir) during the clock steps.

During a step the first level of the injector lies far below the band edge of the well, so nothing enters through the s
shell. The p, d and f levels of the injector can still lie inside the filled band of the well, and an electron can then
enter through one of them. A third terminal that empties the well, or a smaller offset, suppresses this.

Model [DR] (golden rule, two-dimensional harmonic-oscillator dot, a plane-wave-like well state of the same transverse
form): the rate into a level is the number of free places times 1 / fill_ps, times the form factor of the shell at the
well state's momentum relative to that of the s shell at the fill level, times the occupied well states that reach the
level (Gaussian of the dot level, with the optical-phonon satellites of an entering carrier).

Energies in meV above the band edge of the well, times in ps, temperatures in K.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KB_MEV_K = 0.08617333262                     # Boltzmann constant [meV / K]
HB2_2M0_MEV_NM2 = 38.09982                   # hbar^2 / 2 m0 [meV nm^2]

_E_MAX = 400.0                               # meV, top of the energy integral [A: numerical]
_DE = 0.25                                   # meV, energy step [A: numerical]
_K_PHONONS = range(-3, 9)                    # optical phonons given to the lattice [A: numerical]
_HALF_WINDOW = 10.0                          # standard deviations of the level kept in the integral [A: numerical]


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


@dataclass(frozen=True)
class Reservoir:
    fermi_meV: float                 # Fermi level above the band edge of the well during the step; negative = emptied well
    fill_ps: float = 40.0            # [A] tunnelling time per free place for an s level at fill_level_meV (well full)
    fill_level_meV: float = 26.0     # level at which fill_ps holds
    mass_ratio: float = 1.0          # [A] well mass / dot mass
    width_meV: float = 2.0           # [A] full width (Gaussian) of the dot level
    huang_rhys: float = 0.077        # [E] optical-phonon coupling of a carrier that enters the dot
    lo_meV: float = 43.0             # InP optical phonon

    def __post_init__(self):
        _finite("fermi_meV", self.fermi_meV)
        for name in ("fill_ps", "fill_level_meV", "mass_ratio", "width_meV", "lo_meV"):
            _positive(name, getattr(self, name))
        _nonneg("huang_rhys", self.huang_rhys)


def shell_form(N: int, x):
    """Mean over the N + 1 orbitals (|m| = N, N-2, ...) of shell N of the two-dimensional oscillator of |psi(k)|^2,
    relative to shell 0 at k = 0; x = (k l)^2 [DR]."""
    if int(N) != N or N < 0:
        raise ValueError(f"N must be a whole number >= 0, got {N}")
    _nonneg("x", x)
    N = int(N)
    xa = np.asarray(x, dtype=float)
    total = np.zeros_like(xa)
    for m in range(-N, N + 1, 2):
        a = abs(m)
        n = (N - a) // 2
        prev, lag = np.zeros_like(xa), np.ones_like(xa)          # generalised Laguerre L_n^a by recurrence
        for k in range(n):
            prev, lag = lag, ((2 * k + 1 + a - xa) * lag - (k + a) * prev) / (k + 1)
        total = total + math.factorial(n) / math.factorial(n + a) * xa**a * lag**2
    out = total * np.exp(-xa) / (N + 1)
    return float(out) if out.ndim == 0 else out


def fermi_level_meV(density_cm2: float, mass: float, T_K: float) -> float:
    """Fermi level above the band edge of a two-dimensional well (spin 2) with the given electron density [DR]."""
    _positive("density_cm2", density_cm2)
    _positive("mass", mass)
    _positive("T_K", T_K)
    kT = KB_MEV_K * T_K
    y = 2.0 * math.pi * HB2_2M0_MEV_NM2 * density_cm2 * 1e-14 / (mass * kT)
    return kT * (y + math.log(-math.expm1(-y)))                  # ln(exp(y) - 1) without overflow


def places(first_meV, U_meV, gap_meV, electrons_left=1, shells=3) -> tuple:
    """((level, free places, shell), ...) of the injector for the shells 0 .. `shells`, with one or no electron left.
    The charging factors 0.81 (p) and 0.69 (d and above) of the remaining electron are [A]."""
    _finite("first_meV", first_meV)
    _nonneg("U_meV", U_meV)
    _positive("gap_meV", gap_meV)
    if electrons_left not in (0, 1):
        raise ValueError(f"electrons_left must be 0 or 1, got {electrons_left}")
    if int(shells) != shells or shells < 0:
        raise ValueError(f"shells must be a whole number >= 0, got {shells}")
    out = []
    for N in range(int(shells) + 1):
        charge = 0.0 if electrons_left == 0 else (1.0, 0.81, 0.69)[min(N, 2)] * U_meV
        out.append((first_meV + N * gap_meV + charge, 2 * (N + 1) - (electrons_left if N == 0 else 0), N))
    return tuple(out)


def refill_rates(reservoir: Reservoir, places, gap_meV, T_K) -> tuple:
    """Rate [1/ps] into each place group of `places`, from the well into a dot with s-p gap gap_meV [DR]."""
    _positive("gap_meV", gap_meV)
    _positive("T_K", T_K)
    res = reservoir
    kT = KB_MEV_K * T_K
    x_per_meV = 2.0 * res.mass_ratio / gap_meV
    fill = 1.0 / res.fill_ps / shell_form(0, x_per_meV * res.fill_level_meV)
    nB = 1.0 / math.expm1(min(res.lo_meV / kT, 690.0))
    S = res.huang_rhys
    weights = [(k, math.exp(-S * (2.0 * nB + 1.0)) * (S * (nB + 1.0 if k >= 0 else nB)) ** abs(k)
                / math.factorial(abs(k))) for k in _K_PHONONS]
    rates = []
    for level, free, N in places:
        total = 0.0
        for k, w in weights:
            sigma = math.sqrt(res.width_meV**2 + 16.0 * abs(k)) / math.sqrt(8.0 * math.log(2.0))
            centre = level + k * res.lo_meV
            lo = max(0.0, centre - _HALF_WINDOW * sigma)
            hi = min(_E_MAX, centre + _HALF_WINDOW * sigma)
            if w == 0.0 or hi <= lo:
                continue
            step = min(_DE, 0.25 * sigma)                        # finer for a narrow level
            E = np.linspace(lo, hi, int(math.ceil((hi - lo) / step)) + 1)
            gauss = np.exp(-0.5 * ((E - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
            occ = 1.0 / (np.exp(np.minimum((E - res.fermi_meV) / kT, 690.0)) + 1.0)
            f = gauss * occ * shell_form(N, x_per_meV * E)
            total += w * float(np.sum(f[1:] + f[:-1]) * 0.5 * (E[1] - E[0]))
        rates.append(free * fill * total)
    return tuple(rates)


def refill_chance(rates, step_ps) -> float:
    """Chance that at least one electron enters within step_ps."""
    _nonneg("rates", rates)
    _nonneg("step_ps", step_ps)
    return float(-math.expm1(-step_ps * math.fsum(rates)))
