"""Default seed-and-hold bias cycle of the electron-hole turnstile ("auto" protocol), shared by the composable
engine (compose/turnstile_drive.resolve) and the nitride turnstile loading mode (nitride_turnstile).

[DR]/[A] recipe of the turnstile physics brief section 17a (2026-12-22). Energies meV, rates 1/ns, times ns.
"""
from __future__ import annotations

import math


def auto_recipe(dot, kT: float, cold: bool, Ge: float, Gh: float) -> tuple:
    """-> (x_seed, x_hold, y_hold, (t_reset, t_seed, t_hold)). `dot` is a turnstile.DotParams, cold is
    kT <= U_min / 20, Ge and Gh the resolved tunnel rates (the recipe default is 0.2 Gamma_r and, when not cold,
    2 Gamma_r, cold 20 Gamma_r)."""
    x_seed = dot.U_ee / 2.0 if cold else -kT * math.log(2.0)
    x_hold = (-dot.U_eh + min(0.0, dot.U_ee - dot.U_eh)) / 2.0 if cold else -(dot.U_eh + 8.0 * kT)
    y_hold = (-dot.U_eh + min(0.0, dot.U_hh - dot.U_eh)) / 2.0
    times = (6.0 / Gh, 4.0 / Ge, 7.0 / float(dot.Gamma_r))
    return x_seed, x_hold, y_hold, times


def default_rates(Gamma_r: float, cold: bool) -> tuple:
    """(Gamma_e, Gamma_h) of the recipe."""
    return 0.2 * Gamma_r, (20.0 if cold else 2.0) * Gamma_r
