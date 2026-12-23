"""One-way electrical single-photon source: one electron into a dot with full hole shells, inside a cavity.

The cycle: the hole shells are kept full and exactly one electron is injected. Recombination puts a photon into a
closed cavity and leaves a vacancy in the hole s shell. The other holes refill the vacancy (how fast is an
assumption, see Refill), and the full shell then blocks reabsorption, so the transfer is one-way. The dot can be parked on the cavity resonance;
for the release it is shifted off resonance by a small bias step and the cavity output is opened by a clock.
The acoustic phonons (and, if the bath carries it, the zero-phonon linewidth) are treated by the process tensor of
fsim_core.swept_cavity.

States: E = electron present, no photon (the only state that couples to the bath, like X in swept_cavity);
V = photon in the mode, vacancy in the hole s shell; F = photon in the mode, shell full again. Coherence exists
only between E and V. With G = g polarisation_factor, kappa = kappa_out(t) + kappa_int, Gamma = loss of the electron
into other channels, r = 1 / refill time, b = back ratio, D(t) = zero-phonon E_dot - E_cavity and lam the polaron
shift of the bath [DR]:

    d rho_EE = -(Gamma/hbar) rho_EE + (iG/hbar)(rho_EV - rho_VE)
    d rho_EV = [-i(D+lam)/hbar - (Gamma+kappa)/(2 hbar) - r/2] rho_EV + (iG/hbar)(rho_EE - rho_VV)
    d rho_VV = -(kappa/hbar + r) rho_VV + r b rho_FF + (iG/hbar)(rho_VE - rho_EV)
    d rho_FF = r rho_VV - (kappa/hbar + r b) rho_FF

Two-time function of the emitted light. O = a rho has the components |V0><E|, |V0><V1|, |F0><F1| (V0, F0 = the
same dot state without the photon) with start values rho_VE, rho_VV, rho_FF, and

    d O1 = [+i(D+lam)/hbar - Gamma/(2 hbar) - r/2] O1 + (iG/hbar) O2
    d O2 = [-kappa/(2 hbar) - r] O2 + (iG/hbar) O1 + r b O3
    d O3 = r O2 - [kappa/(2 hbar) + r b] O3
    G1(t', t) = O2 + O3

The refill keeps the photon's coherence because it acts in the same way with and without the photon: a jump
V -> F on V0 and V1 together carries O2 into O3 and the reverse jump carries it back.

    photons = int kappa_out(t) (rho_VV + rho_FF) dt / hbar
    M = 2 int dt int_{t'>t} dt' kappa_out(t) kappa_out(t') |G1(t', t)|^2 / (int kappa_out G1(t, t) dt)^2

Units as in swept_cavity: energies in ueV unless the name says meV, times in ps, temperature in K. Times count
from the start of the loading. Nothing here is wired into the composable engine or the Studio.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.linalg import expm

from fsim_core import swept_cavity as sc

HBAR, KB = sc.HBAR, sc.KB

_VV, _VE, _EV, _EE, _FF = range(5)          # system components of the density matrix
_J = np.array([0, 1, 2, 3, 0])              # bath tensor of each, j = 2 s + s' with s = 1 for E


@dataclass(frozen=True)
class Refill:
    """Refill of the hole s shell by the other holes.

    The 5 ps are assumed [A]; nobody has measured the refill of a dot with five holes that we know of. Measured in
    related dots at low temperature, with one or two carriers: one hole 161 ps at 4.4 meV and 47 ps at 2.9 meV (Yan
    et al., arXiv:2212.10749 [V]), one electron about 85 ps at 17.7 meV (Loebl et al., arXiv:1911.11784 [V]), the
    p-shell exciton 110 ps at 20 meV (Suzuki et al., arXiv:1808.07527 [V]).
    """
    time_ps: float = 5.0            # [A]
    gap_meV: float = 25.0           # s-p gap of the majority carriers [A]
    carriers: int = 6               # majority carriers before recombination, 3 to 6
    back_ratio: float | None = None  # overrides the state counting

    def ratio(self, T_K) -> float:
        """Thermal back ratio b of the reverse over the forward refill rate.

        b = 2 C(4, N-2) / C(4, N-3) exp(-gap / k_B T), by counting the states of N holes in one s shell and one
        p shell (4 p states) before and after the refill [DR]. N = 3, 4, 5, 6 gives 8, 3, 4/3, 1/2.
        """
        _check_refill(self)
        sc._positive("T_K", T_K)
        if self.back_ratio is not None:
            return float(self.back_ratio)
        n = int(self.carriers)
        return float(2.0 * comb(4, n - 2) / comb(4, n - 3) * np.exp(-1000.0 * self.gap_meV / (KB * T_K)))


@dataclass(frozen=True)
class Cycle:
    """One clock cycle. Times count from the start of the loading."""
    g_ueV: float                            # neutral-exciton coupling
    kappa_out_ueV: float                    # output when open
    kappa_int_ueV: float = 1.0
    kappa_closed_ueV: float = 0.0           # leak into the output while closed
    gamma_loss_ueV: float = 0.5485          # [A], as in swept_cavity
    polarisation_factor: float = 2 ** -0.5  # one electron spin, linearly polarised mode [DR]
    tau_load_ps: float = 5.0                # electron arrives with density exp(-t/tau)/tau; 0 = at t = 0
    detuning_meV: float = 0.0               # while parked
    shift_meV: float = 10.0                 # added detuning after the shift
    shift_at_ps: float = 30.0
    shift_ps: float = 15.0                  # linear, 0 = step
    open_at_ps: float | None = 40.0         # None = always open
    open_rise_ps: float = 0.0               # linear rise from kappa_closed to kappa_out
    tail_ps: float | None = None            # after the later of shift end and opening end; None = min(14 hbar/kappa_out, 1500)


@dataclass(frozen=True)
class CycleResult:
    """overlap is the two-photon overlap M of everything that leaves through the output (leak before the opening
    included) and photons their number per injected electron. p_photon is rho_VV + rho_FF (photon in the mode),
    p_vacancy is rho_VV (photon in the mode, hole s shell still empty). The two values at the opening are NaN
    when the output is always open."""
    overlap: float
    photons: float
    stored_at_open: float           # photon in the mode when the output opens
    p_electron_at_open: float
    lost_inside: float              # through kappa_int
    lost_electron: float            # through gamma_loss
    left_at_end: float              # electron + photon still there
    t_ps: np.ndarray
    p_electron: np.ndarray
    p_photon: np.ndarray
    p_vacancy: np.ndarray
    flux_per_ps: np.ndarray
    detuning_meV: np.ndarray
    kappa_out_ueV: np.ndarray
    notes: tuple


def plateau(back_ratio) -> float:
    """Stored photon in the resonant, lossless limit [DR]: P_E = P_V = b P_F, so (1 + b) / (1 + 2 b)."""
    sc._nonneg("back_ratio", back_ratio)
    return float((1.0 + back_ratio) / (1.0 + 2.0 * back_ratio))


# ------------------------------------------------------------------ validation

def _check_refill(refill):
    sc._positive("time_ps", refill.time_ps)
    sc._nonneg("gap_meV", refill.gap_meV)
    if not isinstance(refill.carriers, (int, np.integer)) or not 3 <= refill.carriers <= 6:
        raise ValueError(f"carriers must be an integer from 3 to 6, got {refill.carriers!r}")
    if refill.back_ratio is not None:
        sc._nonneg("back_ratio", refill.back_ratio)


def _check_cycle(cycle):
    for name in ("g_ueV", "kappa_out_ueV", "kappa_int_ueV", "kappa_closed_ueV", "gamma_loss_ueV",
                 "polarisation_factor", "tau_load_ps", "shift_at_ps", "shift_ps", "open_rise_ps"):
        sc._nonneg(name, getattr(cycle, name))
    for name in ("open_at_ps", "tail_ps"):
        if getattr(cycle, name) is not None:
            sc._nonneg(name, getattr(cycle, name))
    sc._finite("detuning_meV", cycle.detuning_meV)
    sc._finite("shift_meV", cycle.shift_meV)


# ------------------------------------------------------------------ time profiles

def _detuning_meV(cycle, t):
    """E_dot - E_cavity at times t (ps)."""
    if cycle.shift_ps > 0:
        frac = np.clip((t - cycle.shift_at_ps) / cycle.shift_ps, 0.0, 1.0)
    else:
        frac = (t >= cycle.shift_at_ps).astype(float)
    return cycle.detuning_meV + cycle.shift_meV * frac


def _kappa_steps(cycle, edges):
    """Mean output coupling [ueV] inside each time step."""
    if cycle.open_at_ps is None:
        return np.full(edges.size - 1, float(cycle.kappa_out_ueV))
    rise = cycle.open_rise_ps
    if rise > 0:
        x = np.clip(edges - cycle.open_at_ps, 0.0, None)
        area = np.where(x < rise, x**2 / (2.0 * rise), x - rise / 2.0)   # integral of the opening ramp
        frac = np.clip(np.diff(area) / np.diff(edges), 0.0, 1.0)
    else:
        frac = sc._fraction_inside(edges, cycle.open_at_ps, np.inf)
    return cycle.kappa_closed_ueV + (cycle.kappa_out_ueV - cycle.kappa_closed_ueV) * frac


# ------------------------------------------------------------------ dynamics

def _step_propagators(cycle, D_ueV, kappa_out, shift, r, b, dt):
    """Half-step propagators of the system part, one for each distinct (detuning, kappa_out) pair.

    Returns (M, m, index): M[u] acts on the five density-matrix components, m[u] on the three components of
    O = a rho, and index maps a step to u.
    """
    pairs, index = np.unique(np.stack([D_ueV, kappa_out], axis=1), axis=0, return_inverse=True)
    n = len(pairs)
    iG = 1j * cycle.g_ueV * cycle.polarisation_factor / HBAR
    Gam = cycle.gamma_loss_ueV / HBAR
    kap = (pairs[:, 1] + cycle.kappa_int_ueV) / HBAR
    delta = (pairs[:, 0] + shift) / HBAR

    L = np.zeros((n, 5, 5), complex)
    L[:, _EE, _EE] = -Gam
    L[:, _EE, _EV], L[:, _EE, _VE] = iG, -iG
    L[:, _EV, _EV] = -1j * delta - (Gam + kap) / 2.0 - r / 2.0
    L[:, _EV, _EE], L[:, _EV, _VV] = iG, -iG
    L[:, _VE, _VE] = 1j * delta - (Gam + kap) / 2.0 - r / 2.0
    L[:, _VE, _EE], L[:, _VE, _VV] = -iG, iG
    L[:, _VV, _VV] = -(kap + r)
    L[:, _VV, _FF] = r * b
    L[:, _VV, _VE], L[:, _VV, _EV] = iG, -iG
    L[:, _FF, _VV] = r
    L[:, _FF, _FF] = -(kap + r * b)

    A = np.zeros((n, 3, 3), complex)
    A[:, 0, 0] = 1j * delta - Gam / 2.0 - r / 2.0
    A[:, 0, 1] = A[:, 1, 0] = iG
    A[:, 1, 1] = -kap / 2.0 - r
    A[:, 1, 2] = r * b
    A[:, 2, 1] = r
    A[:, 2, 2] = -kap / 2.0 - r * b
    return expm(L * dt / 2.0), expm(A * dt / 2.0), index.reshape(-1)


def _overlap_sum(bath, E, weights, m_half, index):
    """2 int dt int_{t' > t} dt' w(t) w(t') |G1(t', t)|^2 by backward recursion.

    E[n] is O = a rho at node n, shape (3, chi). Q is a positive matrix of size 3 chi (component first) that
    collects all later detection times. One step is V = (m x 1) B (m x 1) with B block diagonal (q[1], q[0],
    q[0]), so V^dag Q V is done block by block, using that Q is Hermitian.
    """
    chi = bath.vl.size
    size = 3 * chi
    A1, A0 = bath.q[1].T, bath.q[0].T
    A1h, A0h = A1.conj().T, A0.conj().T
    c = np.concatenate([np.zeros(chi), bath.vr, bath.vr])      # G1 = c . O
    cc = np.outer(c.conj(), c)
    E = E.reshape(len(E), size)
    a, b, d = slice(0, chi), slice(chi, 2 * chi), slice(2 * chi, size)

    def mix(Q, m):                                             # (m x 1)^dag Q (m x 1)
        Y = (m.conj().T @ Q.reshape(3, -1)).reshape(size, size)
        return np.matmul(m.T, Y.reshape(size, 3, chi)).reshape(size, size)

    N = len(E) - 1
    Q = cc * weights[N]
    total = weights[N] * (E[N].conj() @ (Q / 2.0) @ E[N]).real
    H = np.empty((size, size), complex)
    for n in range(N - 1, -1, -1):
        m = m_half[index[n]]
        Q = mix(Q, m)
        H[a, a] = A1h @ Q[a, a] @ A1
        T = A1h @ Q[a, chi:]
        H[a, b] = T[:, :chi] @ A0
        H[a, d] = T[:, chi:] @ A0
        T = A0h @ Q[b, chi:]
        H[b, b] = T[:, :chi] @ A0
        H[b, d] = T[:, chi:] @ A0
        H[d, d] = A0h @ Q[d, d] @ A0
        H[b, a] = H[a, b].conj().T
        H[d, a] = H[a, d].conj().T
        H[d, b] = H[b, d].conj().T
        Q = mix(H, m)
        e = E[n]
        total += weights[n] * (e.conj() @ (Q @ e + cc @ e * (weights[n] / 2.0))).real
        Q += cc * weights[n]
    return 2.0 * total


def run(bath: sc.Bath, cycle: Cycle, refill: Refill | None = Refill(), *, want_overlap: bool = True) -> CycleResult:
    """One cycle: loading, one-way transfer into the cavity, shift and release.

    refill = None means no refill (r = 0). Photons that leak before the opening count in photons and in the
    overlap. overlap is NaN when want_overlap is False or no photon leaves.
    """
    if not isinstance(bath, sc.Bath):
        raise ValueError(f"bath must be a swept_cavity.Bath, got {type(bath).__name__}")
    if not isinstance(cycle, Cycle):
        raise ValueError(f"cycle must be a Cycle, got {type(cycle).__name__}")
    if refill is not None and not isinstance(refill, Refill):
        raise ValueError(f"refill must be a Refill or None, got {type(refill).__name__}")
    _check_cycle(cycle)
    r, b = 0.0, 0.0
    if refill is not None:
        b = refill.ratio(bath.T_K)
        r = 1.0 / refill.time_ps
    dt = bath.dt_ps

    tail = cycle.tail_ps
    if tail is None:
        tail = min(14.0 * HBAR / cycle.kappa_out_ueV, 1500.0) if cycle.kappa_out_ueV > 0 else 1500.0
    opened = 0.0 if cycle.open_at_ps is None else cycle.open_at_ps + cycle.open_rise_ps
    N = int(round((max(cycle.shift_at_ps + cycle.shift_ps, opened) + tail) / dt))
    if N < 1:
        raise ValueError("tail_ps, shift_at_ps, shift_ps and open_at_ps add up to less than one time step dt_ps")
    edges = np.arange(N + 1) * dt
    kappa = _kappa_steps(cycle, edges)
    D_ueV = 1000.0 * _detuning_meV(cycle, edges[:-1] + dt / 2.0)
    M_half, m_half, index = _step_propagators(cycle, D_ueV, kappa, bath.polaron_shift_ueV, r, b, dt)

    # forward: R[n] is the density matrix, (bath index, component), at time n dt
    chi = bath.vl.size
    qT = bath.q.transpose(0, 2, 1)[_J]
    R = np.zeros((N + 1, chi, 5), complex)
    load = np.zeros(N)
    tau = cycle.tau_load_ps
    if tau == 0:
        R[0, :, _EE] = bath.vl
    else:
        load = np.exp(-edges[:-1] / tau) - np.exp(-edges[1:] / tau)
    for n in range(N):
        MT = M_half[index[n]].T
        x = (R[n] @ MT).T[:, :, None]
        x = np.matmul(qT, x)[:, :, 0].T
        R[n + 1] = x @ MT
        R[n + 1, :, _EE] += load[n] * bath.vl
    P = np.einsum("nac,a->nc", R, bath.vr).real
    p_e, p_v = P[:, _EE], P[:, _VV]
    p_ph = p_v + P[:, _FF]

    out_w = sc._node_weights(kappa, dt)
    all_w = sc._node_weights(np.ones(N), dt)
    photons = float(out_w @ p_ph) / HBAR
    lost_inside = float(all_w @ p_ph) * cycle.kappa_int_ueV / HBAR
    lost_electron = float(all_w @ p_e) * cycle.gamma_loss_ueV / HBAR
    left = float(p_e[-1] + p_ph[-1])

    overlap = float("nan")
    if want_overlap and photons > 0:
        E = R[:, :, [_VE, _VV, _FF]].transpose(0, 2, 1)
        overlap = float(_overlap_sum(bath, E, out_w, m_half, index) / (photons * HBAR) ** 2)

    stored = at_open = float("nan")
    if cycle.open_at_ps is not None:
        stored = float(np.interp(cycle.open_at_ps, edges, p_ph))
        at_open = float(np.interp(cycle.open_at_ps, edges, p_e))

    node_kappa = np.concatenate([kappa[:1], (kappa[1:] + kappa[:-1]) / 2.0, kappa[-1:]])
    notes = []
    if cycle.g_ueV * dt / HBAR > 0.2:
        notes.append(f"g dt / hbar = {cycle.g_ueV * dt / HBAR:.2f} exceeds 0.2: reduce dt_ps")
    if bath.info["trace_error"] > 1e-3:
        notes.append(f"bath trace error {bath.info['trace_error']:.1e} exceeds 1e-3")
    if bath.info["coherence_error"] > 5e-3:
        notes.append(f"bath coherence error {bath.info['coherence_error']:.1e} exceeds 5e-3")
    if left > 0.01:
        notes.append(f"more than 1 % is left at the end of the tail (electron plus photon {left:.3f})")

    return CycleResult(overlap=overlap, photons=photons, stored_at_open=stored, p_electron_at_open=at_open,
                       lost_inside=lost_inside, lost_electron=lost_electron, left_at_end=left, t_ps=edges,
                       p_electron=p_e, p_photon=p_ph, p_vacancy=p_v, flux_per_ps=node_kappa * p_ph / HBAR,
                       detuning_meV=_detuning_meV(cycle, edges), kappa_out_ueV=node_kappa, notes=tuple(notes))
