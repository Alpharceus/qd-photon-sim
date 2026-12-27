"""The release of the stored photon with a real gate: the lines of the optical dot B for 4 to 8 holes, the field
shift of those lines, and the random change of the hole number while the output opens. Calculated, nothing measured.

The exact cavity run (oneway_source.run_source) carries one line and a fixed hole number. It is therefore run once at
the field shift of the opening, so the phonon wings of that line at the true shift are in the exact run, and corrected
by a Markov model of the same cycle: photons x ratio and overlap + difference of the model with every line of every hole
number, the field shift of the opening and the hole jumps, over the model with one line at the same shift [DR, A]. What
the model still leaves out is the phonon-wing light of the other lines and hole numbers. The model holds the electron in A, the electron in B with 4 to 8
holes, one photon state per line and the refilled state; the holes jump with the rates of the hole contact at one
electron in A and one in B. A jump ends the phase of the light being made [A, the careful choice]. The two-time
function is carried through the same equations. The phonon wings are left out of the model.

With a chosen counting window (open_ps > 0) the output then closes: its width falls linearly from the open width to the
leak in close_ps with the gate at the open level, and light, first-order coherence and overlap are followed until it is
closed, in the exact run and in the model [DR]; the linear fall itself is an assumption [A]. What is still in the cavity
then is not counted here.

Field shift of a line at a level (the gain of the electron hop; negative at the opening): sign x dipole x (F - F0) -
quadratic x (F^2 - F0^2), F = F0 - level / distance [DR]. The dipole length is an estimate: 0.4 nm for InAs dots in
GaAs (Fry et al., Phys. Rev. Lett. 84, 733, 2000) [E]; 0.14 nm and 0.19 ueV per (kV/cm)^2 for InAs dots in InP
(Aghaeimeibodi et al., Appl. Phys. Lett. 114, 071105, 2019) [E]; neither paper has been opened here. The direction
(sign) is not known for a dot with six holes [A].

Units: meV, ps, nm, K.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from . import oneway_source as osm
from . import swept_cavity as sc

HBAR = osm.HBAR_MEV                  # meV ps
HOLES = (4, 5, 6, 7, 8)
_REFERENCE_LEVEL_MEV = -105.0        # [A: numerical] level of the electron hop in the model's one-line comparison run
STEP_FIELD_KVCM = 18.0               # [DR] field at the two dots in the step, gate stack of the InGaAsP source
_WEIGHT_MIN, _LINES = 0.04, 4        # [A: numerical] lines kept for one hole number
_DT_PS = 0.25                        # [A: numerical] time step of the model
_TAIL_PS = 110.0                     # [A: numerical] time followed after the opening when no window is given


def field_shift_meV(level_meV, distance_nm, dipole_nm=0.4, sign=-1.0, quadratic_ueV=0.0, step_field=STEP_FIELD_KVCM):
    """Shift of every line of B at a level (meV, scalar or array) [DR]. quadratic_ueV is in ueV per (kV/cm)^2; sign
    -1: the field of a negative level moves the line down."""
    dF = np.asarray(level_meV, dtype=float) / distance_nm * 10.0                  # kV/cm
    F = step_field - dF
    v = sign * dipole_nm * (-dF) * 0.1 - 1e-3 * quadratic_ueV * (F * F - step_field * step_field)
    return float(v) if np.ndim(v) == 0 else v


@lru_cache(maxsize=16)
def lines(states) -> dict:
    """{N: ((detuning from the cavity, weight), ...)} for 4 to 8 holes of a hole_layer.HoleStates, strongest first.
    All on one scale: the cavity sits on the strongest line of six holes [DR]."""
    ref = states._ground(6, True) - states._ground(5, False)
    cavity = states.lines(6)[0][0]
    out = {}
    for N in HOLES:
        base = states._ground(N, True) - states._ground(N - 1, False) - ref
        out[N] = tuple((float(base + e - cavity), float(w)) for e, w, _ in states.lines(N, _WEIGHT_MIN)[:_LINES])
    return out


def hole_jumps(pair, tau_ps, lever, level_meV, T_K):
    """[(N from, N to, rate 1/ps)] of the hole contact with the electron in B and one left in A; the contact level
    moves by lever x level from the middle of the six-hole plateau [DR]."""
    contact = osm.HoleContact(tau_ps=tau_ps, fermi_meV=osm.middle_meV(pair) + lever * level_meV)
    return osm._hole_jumps(pair, contact, T_K, 1, 1)


def holes_with_electron(pair, tau_ps, lever, level_meV, T_K) -> dict:
    """{N: probability} of the hole number in equilibrium with the contact at this level, the electron in B [DR]."""
    rate = {(a, b): v for a, b, v in hole_jumps(pair, tau_ps, lever, level_meV, T_K)}
    first = min(a for a, _ in rate)
    logs = {first: 0.0}
    while (first, first + 1) in rate:                       # logarithms: at a few kelvin a rate back is zero
        up, down = (max(rate[k], 1e-300) for k in ((first, first + 1), (first + 1, first)))
        logs[first + 1] = logs[first] + math.log(up) - math.log(down)
        first += 1
    top = max(logs.values())
    p = {N: math.exp(v - top) for N, v in logs.items()}
    total = sum(p.values())
    return {N: v / total for N, v in p.items()}


def gate_line(states, pair, tau_ps, lever, T_K, distance_nm, dipole_nm, sign, quadratic_ueV):
    """line(levels) -> (detunings, weights), one row per level and one column per line of 4 to 8 holes, for gate_clock:
    the weight of a line is P(N) x its own weight, P(N) the hole number in equilibrium with the contact at that level
    with the electron in B (holes_with_electron), and its detuning carries the field shift of the level [DR]."""
    table = [(N, d, w) for N, v in lines(states).items() for d, w in v]
    det0, weight0 = np.array([d for _, d, _ in table]), np.array([w for _, _, w in table])

    def line(levels):
        levels = np.atleast_1d(levels)
        P = [holes_with_electron(pair, tau_ps, lever, float(lv), T_K) for lv in levels]
        weight = np.array([[p.get(N, 0.0) for N, _, _ in table] for p in P]) * weight0
        shift = field_shift_meV(levels, distance_nm, dipole_nm, sign, quadratic_ueV)
        return det0[None, :] + np.atleast_1d(shift)[:, None], weight

    return line


def phonon_factor(ph, T_K) -> float:
    """<B> of the dot's phonons: the factor on the coupling in the model [DR]."""
    w, J = sc._card_spectral_density(ph)
    S = sc.lineshape(w, J, T_K, np.arange(0.0, 40.0, 0.01))[2]
    return math.sqrt(math.exp(-float(np.real(S))))


def _model(line_table, *, rates, pair, cavity, B, refill_ps, width_ueV, t_on, clock, level, shift, jumps,
           open_ps=0.0, close_ps=0.0):
    """(photons, overlap) of one cycle of the model. line_table = {N: lines}; shift = shift of every line at the end of
    the opening; jumps(level) -> hole jumps, or None; open_ps > 0: the light is counted until open_ps after the start of
    the opening (also with a shift that lasts longer), else until _TAIL_PS after shift and ramp. open_ps > 0 and close_ps > 0: the output then closes in close_ps and the
    light is counted until it is closed."""
    g0 = cavity.g_ueV * 1e-3 * cavity.polarisation_factor / HBAR                  # 1/ps
    r = 1.0 / refill_ps
    gam = cavity.gamma_loss_ueV * 1e-3 / HBAR
    kin, kout, leak = (v * 1e-3 / HBAR for v in (cavity.kappa_int_ueV, cavity.kappa_out_ueV, cavity.kappa_closed_ueV))
    wz = width_ueV * 1e-3 / HBAR
    t2 = pair.tunnel_meV**2
    Ns = tuple(line_table)
    iS = 0
    iE = {N: 1 + i for i, N in enumerate(Ns)}
    n0 = 1 + len(Ns)
    L = [(N, k) for N in Ns for k in range(len(line_table[N]))]
    iV = {q: n0 + i for i, q in enumerate(L)}
    iF = n0 + len(L)
    iu = {q: iF + 1 + 2 * i for i, q in enumerate(L)}
    dim = iF + 1 + 2 * len(L)
    nO = 2 * len(L) + 1                                             # O1, O2 per line, O3
    ramp, delay, rise = max(clock.shift_ps, 1e-9), clock.open_delay_ps, max(clock.open_rise_ps, 1e-9)
    dt = _DT_PS
    tail = open_ps - clock.open_rise_ps if open_ps > 0.0 else _TAIL_PS
    last = delay + rise if open_ps > 0.0 else max(ramp, delay + rise)       # a chosen window ends on time
    steps = int(round((t_on + last + tail) / dt))
    n_window = steps
    if open_ps > 0.0:
        steps += int(round(close_ps / dt))
    tm = (np.arange(steps) + 0.5) * dt
    frac = np.clip((tm - t_on) / ramp, 0.0, 1.0)
    kap_o = leak + (kout - leak) * np.clip((tm - t_on - delay) / rise, 0.0, 1.0)
    if steps > n_window:                                    # the output closes after the window
        kap_o[n_window:] = leak + (kap_o[n_window:] - leak) * (1.0 - np.clip((tm[n_window:] - n_window * dt) / close_ps,
                                                                             0.0, 1.0))
    Ps, POs, cache = [], [], {}
    for n in range(steps):
        key = (round(float(frac[n]), 6), round(float(kap_o[n]), 9))
        if key not in cache:
            lv = level * frac[n]
            moved = shift * frac[n]
            h_in = 2 * t2 * rates.rate(lv)
            h_out = t2 * rates.rate(-lv)
            kap = kap_o[n] + kin
            A = np.zeros((dim, dim))
            O = np.zeros((nO, nO), complex)
            A[iS, iS] -= h_in
            A[iE[6], iS] += h_in
            A[iE[6], iE[6]] -= h_out
            A[iS, iE[6]] += h_out
            hop = {(a, b): v for a, b, v in jumps(lv) if a in iE and b in iE} if jumps else {}
            outr = {N: sum(v for (a, _), v in hop.items() if a == N) for N in Ns}
            for (a, b), v in hop.items():
                A[iE[b], iE[a]] += v
                A[iE[a], iE[a]] -= v
            A[iF, iF] -= kap
            for N in Ns:
                A[iE[N], iE[N]] -= gam
                for k, (d0, w) in enumerate(line_table[N]):
                    q = (N, k)
                    g = g0 * B * math.sqrt(w)
                    D = (d0 + moved) / HBAR
                    lost = r / 2 + wz / 2 + outr[N] / 2
                    dec = (gam + kap + (h_out if N == 6 else 0.0)) / 2 + lost
                    u, v = iu[q], iu[q] + 1
                    A[u, u] -= dec
                    A[v, v] -= dec
                    A[u, v] += D
                    A[v, u] -= D
                    A[v, iE[N]] += g
                    A[v, iV[q]] -= g
                    A[iE[N], v] -= 2 * g
                    A[iV[q], v] += 2 * g
                    A[iV[q], iV[q]] -= kap + r
                    A[iF, iV[q]] += r
                    j = L.index(q)
                    o1, o2, o3 = 2 * j, 2 * j + 1, nO - 1
                    O[o1, o1] += 1j * D - ((gam + (h_out if N == 6 else 0.0)) / 2 + lost)
                    O[o1, o2] += 1j * g
                    O[o2, o2] += -kap / 2 - r
                    O[o2, o1] += 1j * g
                    O[o3, o2] += r
            O[nO - 1, nO - 1] += -kap / 2
            cache[key] = (expm(A * dt), expm(O * dt))
        Ps.append(cache[key][0])
        POs.append(cache[key][1])
    X = np.empty((steps + 1, dim))
    X[0] = 0.0
    X[0, iS] = 1.0
    for n in range(steps):
        X[n + 1] = Ps[n] @ X[n]
    wgt = kap_o * dt
    Xm = 0.5 * (X[1:] + X[:-1])
    photons = float(wgt @ (Xm[:, [iV[q] for q in L]].sum(1) + Xm[:, iF]))
    Om = np.zeros((steps, nO), complex)
    for j, q in enumerate(L):
        Om[:, 2 * j] = Xm[:, iu[q]] - 1j * Xm[:, iu[q] + 1]           # rho_VE = conj(rho_EV)
        Om[:, 2 * j + 1] = Xm[:, iV[q]]
    Om[:, nO - 1] = Xm[:, iF]
    gvec = np.zeros(nO)
    gvec[1::2] = 1.0
    gvec[nO - 1] = 1.0
    first = int(np.argmax(wgt > 1e-12))
    total = 0.0
    W, ws = np.zeros((steps, nO), complex), np.zeros(steps)
    m = 0
    for n in range(first, steps):                                   # all start vectors are carried forward together
        if m:
            W[:m] = W[:m] @ POs[n].T
            total += 2.0 * wgt[n] * float(ws[:m] @ (np.abs(W[:m] @ gvec) ** 2))
        total += wgt[n] ** 2 * abs(Om[n] @ gvec) ** 2
        W[m], ws[m] = Om[n], wgt[n]
        m += 1
    return photons, float(total / photons**2) if photons > 0 else float("nan")


def release(exact_photons, exact_overlap, *, states, rates, pair, cavity, B, refill_ps, width_ueV, clock, t_on_ps,
            line_weight, level_meV, shift_meV, contact_tau_ps=None, lever=0.0, open_ps=0.0, close_ps=0.0):
    """(photons, overlap) of the release: the exact run at the field shift of the opening, shift_meV, corrected by the
    model. The exact run has the phonon wings of its line at that shift; what the model still leaves out is the wing
    light of the other lines and hole numbers.

    states: hole_layer.HoleStates of B. rates: the hop rates of the exact run. B = phonon_factor(ph, T). clock: the
    Clock of the exact run (shift_ps, open_delay_ps, open_rise_ps); t_on_ps: the end of the steps. line_weight: the
    weight of the single line of the comparison run. level_meV: level of the opening; shift_meV: field shift of every
    line there, also that of the exact run and of the comparison run. contact_tau_ps None: no hole contact, the hole
    number stays. open_ps: the counting window of the exact run (0: the model's own tail). close_ps: the closing after
    that window, the same as in the exact run (used with open_ps > 0 only)."""
    common = dict(rates=rates, pair=pair, cavity=cavity, B=B, refill_ps=refill_ps, width_ueV=width_ueV, t_on=t_on_ps,
                  clock=clock, open_ps=open_ps, close_ps=close_ps)
    jumps = None
    if contact_tau_ps is not None:
        jumps = lambda lv: hole_jumps(pair, contact_tau_ps, lever, float(lv), rates.T_K)
    n0, m0 = _model({6: ((0.0, line_weight),)}, level=_REFERENCE_LEVEL_MEV, shift=shift_meV, jumps=None, **common)
    n1, m1 = _model(lines(states), level=level_meV, shift=shift_meV, jumps=jumps, **common)
    return exact_photons * n1 / n0, exact_overlap + m1 - m0
