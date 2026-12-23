"""Swept dot plus cavity, with the exciton coupling to acoustic phonons treated numerically exactly.

The drive: a dot is loaded with one electron-hole pair while it is detuned from a cavity, a clocked bias ramp
sweeps it through the cavity resonance and out the other side, and the photon leaves with the cavity linewidth.
No golden rule and no polaron approximation is used for the phonons. The phonon influence functional is
contracted by iTEBD over the memory depth into a uniform matrix-product form (Link, Tu, Strunz, Phys. Rev.
Lett. 132, 200403 (2024), arXiv:2307.01802; method [RECALLED], reference [V]). That leaves an auxiliary space of dimension chi, after which the dynamics
and the two-time function of the photon are ordinary linear algebra. The zero-phonon broadening w is either
white pure dephasing (Sweep.width_ueV) or an ohmic bath with detailed balance (bath(..., width_ueV=w)); use one of
the two, not both.

States of the one-excitation sector: C (cavity photon, dot empty) = 0 and X (exciton, no photon) = 1. G is the
ground state after the photon has left. The density matrix is a vector over j = 2 s + s', ket s and bra s'.
Units inside this module: energies in ueV, times in ps, temperature in K.

The end of the run acts as a detection gate: excitons left over after the ramp keep feeding the cavity for a
nanosecond or more, so the overlap and the photon number depend on how long photons are counted. See
SweepResult.counted_until_ps and SweepResult.p_exciton_end_of_run.

Nothing here is wired into the composable engine or the Studio.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.special import erf, erfcx

from fsim_core import qd_gf

HBAR = 658.2119569        # ueV ps
KB = 86.17333262          # ueV / K

_SHAPES = ("linear", "smooth", "rc")
_STARTS = ("load", "exciton", "photon")
_KET = np.array([0, 0, 1, 1])      # s of j = 2 s + s'
_BRA = np.array([0, 1, 0, 1])      # s'
_DW = 0.002               # rad/ps, frequency step for the phonon card [A: numerical]
_MEMORY_MIN_PS = 6.0      # [A: numerical]
_MEMORY_MAX_PS = 30.0     # [A: numerical]
_DW_LINEWIDTH = 0.004     # rad/ps, frequency step when the linewidth bath is on [A: numerical]
_WMAX_LINEWIDTH = 90.0    # rad/ps, the Drude tail is long [A: numerical]


# ------------------------------------------------------------------ validation

def _finite(name, value):
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite, got {value}")


def _nonneg(name, value):
    _finite(name, value)
    if np.any(np.asarray(value) < 0):
        raise ValueError(f"{name} must be >= 0, got {value}")


def _positive(name, value):
    _finite(name, value)
    if np.any(np.asarray(value) <= 0):
        raise ValueError(f"{name} must be > 0, got {value}")


# ------------------------------------------------------------------ phonon bath

@dataclass(frozen=True)
class Bath:
    """Uniform process tensor q[j] (chi x chi) with its boundary vectors.

    vl starts a run (bath in equilibrium with the empty dot) and vr traces over the bath. polaron_shift_ueV is
    the reorganisation energy, zpl_weight is exp(-S), info holds chi, coherence_error and trace_error.
    """
    q: np.ndarray
    vl: np.ndarray
    vr: np.ndarray
    polaron_shift_ueV: float
    zpl_weight: float
    dt_ps: float
    T_K: float
    info: dict


def lineshape(omega, J, T_K, t_ps) -> tuple:
    """(G(t), polaron shift in ueV, Huang-Rhys factor S) of the independent-boson model [DR].

    omega in rad/ps (increasing, positive), J(omega) in 1/ps. G(t) = int J/w^2 [coth(hbar w / 2kT)(1 - cos wt)
    + i (sin wt - wt)] dw. The bare-dot coherence is exp(-G(t)). Each sample is weighted by the width of its
    cell, so a midpoint grid gives the midpoint rule.
    """
    w = np.asarray(omega, dtype=float)
    J = np.asarray(J, dtype=float)
    t = np.atleast_1d(np.asarray(t_ps, dtype=float))
    _positive("omega", w)
    if w.ndim != 1 or w.size < 2 or np.any(np.diff(w) <= 0):
        raise ValueError("omega must be a 1-D increasing array with at least two points")
    _nonneg("J", J)
    if J.shape != w.shape:
        raise ValueError("J must have the same shape as omega")
    _positive("T_K", T_K)
    _nonneg("t_ps", t)
    dw = np.gradient(w)
    coth = 1.0 / np.tanh(HBAR * w / (2.0 * KB * T_K))
    f = J / w**2 * dw
    G = np.empty(t.size, dtype=complex)
    for i in range(0, t.size, 64):                     # chunked to bound memory
        wt = np.multiply.outer(t[i:i + 64], w)
        G[i:i + 64] = (1.0 - np.cos(wt)) @ (f * coth) + 1j * ((np.sin(wt) - wt) @ f)
    return G, float(HBAR * np.sum(J / w * dw)), float(np.sum(f * coth))


def _eta(G):
    """Discretised influence coefficients: eta[0] on-site, eta[m] at distance m."""
    return np.concatenate([[G[1]], G[2:] - 2.0 * G[1:-1] + G[:-2]])


def _influence(eta_m):
    """I_m[later, earlier] for the four (ket, bra) pairs."""
    return np.exp(-np.outer(_KET - _BRA, eta_m * _KET - np.conj(eta_m) * _BRA))


def _contract(eta, K, tol, chi_max):
    """iTEBD over the memory depth m = K..1. Returns (q, vl, vr)."""
    GA = np.ones((1, 4, 1), complex)
    GB = GA.copy()
    li = np.ones(1)
    lo = np.ones(1)
    for m in range(K, 0, -1):
        th = np.einsum("a,aib,b,bjc,c->aijc", lo, GA, li, GB, lo, optimize=True)
        a, c = th.shape[0], th.shape[3]
        # two-site swap gate: in, left = later (i) and right = earlier (j); out swapped
        th = np.einsum("ij,aijc->ajic", _influence(eta[m]), th).reshape(a * 4, 4 * c)
        U, sv, V = np.linalg.svd(th, full_matrices=False)
        keep = max(1, min(chi_max, int((sv > tol * sv[0]).sum())))
        sv = sv[:keep] / np.linalg.norm(sv[:keep])
        NL = U[:, :keep].reshape(a, 4, keep) / lo[:, None, None]
        NR = V[:keep].reshape(keep, 4, c) / lo[None, None, :]
        if m == 1:
            left, right, mid, out = NL, NR, sv, lo
        GA, GB, li, lo = NR, NL, lo, sv                # the next layer acts on the other bond
    half = np.diag(np.sqrt(mid))
    q = np.array([half @ right[:, j, :] @ np.diag(out) @ left[:, j, :] @ half for j in range(4)])
    q *= np.diag(_influence(eta[0]))[:, None, None]
    ev, right_vecs = np.linalg.eig(q[0])
    i = np.argmax(np.abs(ev))
    q = q / ev[i]                                      # leading eigenvalue of q[0] is 1
    vr = right_vecs[:, i]
    ev_left, left_vecs = np.linalg.eig(q[0].T)
    vl = left_vecs[:, np.argmax(np.abs(ev_left))]
    return q, vl / (vl @ vr), vr


def _freeze(bath):
    for a in (bath.q, bath.vl, bath.vr):
        a.setflags(write=False)
    return bath


def _check_bath_args(T_K, dt_ps, memory_ps, tol, chi_max):
    _positive("T_K", T_K)
    _positive("dt_ps", dt_ps)
    if memory_ps is not None:
        _positive("memory_ps", memory_ps)
    _positive("tol", tol)
    _positive("chi_max", chi_max)


def bath_from_spectral_density(omega, J, T_K, dt_ps=0.2, memory_ps=14.0, tol=1e-8, chi_max=110) -> Bath:
    """Process tensor for a spectral density J(omega) [1/ps] on a grid in rad/ps.

    tol is the relative singular-value cut of the iTEBD and chi_max the largest auxiliary dimension. The
    info entry coherence_error compares the bare-dot coherence from the tensors with exp(-G(t)), and
    trace_error measures how far the X population is from being conserved by the bath alone.
    """
    _check_bath_args(T_K, dt_ps, memory_ps, tol, chi_max)
    if memory_ps is None:
        raise ValueError("memory_ps must be a number here; use bath() for the automatic choice")
    K = max(1, int(round(memory_ps / dt_ps)))
    n_check = max(K, 60)
    G, shift, S = lineshape(omega, J, T_K, np.arange(max(K + 2, n_check + 1)) * dt_ps)
    q, vl, vr = _contract(_eta(G[:K + 2]), K, tol, int(chi_max))
    v = vl
    coherence = np.empty(n_check, dtype=complex)
    for n in range(n_check):
        v = q[2].T @ v
        coherence[n] = v @ vr
    info = {"chi": int(vl.size),
            "coherence_error": float(np.abs(coherence - np.exp(-G[1:n_check + 1])).max()),
            "trace_error": float(np.abs(q[3] @ vr - vr).max() / np.abs(vr).max())}
    return _freeze(Bath(q, vl, vr, shift, float(np.exp(-S)), float(dt_ps), float(T_K), info))


def _card_spectral_density(ph):
    """(omega [rad/ps], J [1/ps]) of the simulator's phonon card, J = spectral_density(hbar w) / hbar.

    The grid reaches six cutoff frequencies sqrt(2) c_s / l of the smaller confinement length [A: numerical].
    """
    hbar_meV = HBAR * 1e-3
    w_max = max(14.0, 6.0 * np.sqrt(2.0) * ph.c_s_m_s * 1e-3 / min(ph.l_xy_nm, ph.l_z_nm))
    n = int(np.ceil(w_max / _DW))
    w = (np.arange(n) + 0.5) * w_max / n
    return w, qd_gf.spectral_density(hbar_meV * w, ph) / hbar_meV


def linewidth_spectral_density(omega, T_K, width_ueV, cutoff_meV=2.0):
    """Ohmic (Drude) spectral density [1/ps] of a bath that gives the zero-phonon full width width_ueV [DR]:

        J_w(omega) = [w / (2 pi k_B T)] omega / (1 + (omega / omega_c)^2),   omega_c = cutoff / hbar

    omega in rad/ps. The bare-dot coherence decays at late times as exp(-w t / 2 hbar), as for white noise, and
    the bath obeys detailed balance. The cutoff (default 2 meV) is [A]: the true spectrum is unknown, 2 to 5 meV
    is the scale of the acoustic band.
    """
    w = np.asarray(omega, dtype=float)
    _nonneg("omega", w)
    _positive("T_K", T_K)
    _nonneg("width_ueV", width_ueV)
    _positive("cutoff_meV", cutoff_meV)
    omega_c = 1000.0 * cutoff_meV / HBAR
    return width_ueV / (2.0 * np.pi * KB * T_K) * w / (1.0 + (w / omega_c) ** 2)


def _auto_memory(omega, J, T_K, dt_ps):
    """Smallest multiple of dt after which |eta_m| < 1e-6 |eta_0|, within [6, 30] ps [A: numerical]."""
    K_max = max(1, int(round(_MEMORY_MAX_PS / dt_ps)))
    eta = np.abs(_eta(lineshape(omega, J, T_K, np.arange(K_max + 2) * dt_ps)[0]))
    above = np.nonzero(eta > 1e-6 * eta[0])[0]
    last = int(above[-1]) if above.size else 0
    K = min(max(last, int(np.ceil(_MEMORY_MIN_PS / dt_ps - 1e-9))), K_max)
    return K * dt_ps


@lru_cache(maxsize=16)
def _cached_bath(ph, T_K, dt_ps, memory_ps, tol, chi_max, width_ueV, cutoff_meV):
    if ph is None and width_ueV == 0:
        info = {"chi": 1, "coherence_error": 0.0, "trace_error": 0.0}
        return _freeze(Bath(np.ones((4, 1, 1), complex), np.ones(1, complex), np.ones(1, complex), 0.0, 1.0,
                            dt_ps, T_K, info))
    if width_ueV == 0:
        w, J = _card_spectral_density(ph)
    else:
        w_max = _WMAX_LINEWIDTH
        if ph is not None:
            w_max = max(w_max, float(_card_spectral_density(ph)[0][-1]))
        n = int(np.ceil(w_max / _DW_LINEWIDTH))
        w = (np.arange(n) + 0.5) * w_max / n
        J = linewidth_spectral_density(w, T_K, width_ueV, cutoff_meV)
        if ph is not None:
            hbar_meV = HBAR * 1e-3
            J = J + qd_gf.spectral_density(hbar_meV * w, ph) / hbar_meV
    mem = _auto_memory(w, J, T_K, dt_ps) if memory_ps is None else memory_ps
    return bath_from_spectral_density(w, J, T_K, dt_ps, mem, tol, chi_max)


def bath(ph, T_K, dt_ps=0.2, memory_ps=None, tol=1e-8, chi_max=110, width_ueV=0.0, cutoff_meV=2.0) -> Bath:
    """Cached process tensor for a qd_gf.PhononParams card; ph = None means no phonons (chi = 1).

    width_ueV > 0 adds linewidth_spectral_density to the card's J (with ph = None it is the whole bath); the
    polaron shift then includes the Drude part, since detunings are zero-phonon energies.
    """
    _check_bath_args(T_K, dt_ps, memory_ps, tol, chi_max)
    _nonneg("width_ueV", width_ueV)
    _positive("cutoff_meV", cutoff_meV)
    return _cached_bath(ph, float(T_K), float(dt_ps), None if memory_ps is None else float(memory_ps),
                        float(tol), int(chi_max), float(width_ueV), float(cutoff_meV))


# ------------------------------------------------------------------ sweep

@dataclass(frozen=True)
class Sweep:
    """One clock cycle. The detuning is the zero-phonon E_X - E_C. Gate and clock times count from the
    START of the ramp; the run itself starts hold_ps earlier. With gate_start_ps None the gate opens at the
    start of the run, and gate_ps then closes it gate_ps after the start of the ramp."""
    g_ueV: float
    kappa_out_ueV: float
    kappa_int_ueV: float = 0.0
    gamma_loss_ueV: float = 0.5485          # loss into other modes [A]
    width_ueV: float = 0.0                  # added zero-phonon linewidth (full width), white pure dephasing
    start_meV: float = -8.0
    end_meV: float = 5.0
    t_sweep_ps: float = 36.0
    shape: str = "linear"                   # linear | smooth | rc
    hold_ps: float = 100.0
    tau_load_ps: float = 20.0
    open_at_ps: float | None = None         # clocked output: kappa_out is 0 before this time
    gate_start_ps: float | None = None      # detection gate; None = from the beginning
    gate_ps: float | None = None            # gate length; None = to the end
    tail_ps: float | None = None            # None = min(14 hbar / kappa_out, 1500)


@dataclass(frozen=True)
class SweepResult:
    """overlap is the two-photon overlap M of the detected photons, photons the detected photons per cycle
    and photons_total the photons per cycle through the output with no gate. counted_until_ps (from the start
    of the ramp) is where detection stops, at the end of the run or of the gate, and p_exciton_end_of_run is
    the exciton population still waiting at the end of the run. t_ps counts from the start of the run."""
    overlap: float
    photons: float
    photons_total: float
    p_exciton_end_of_sweep: float
    p_cavity_end_of_sweep: float
    photons_before_gate: float
    photons_after_gate: float
    p_exciton_end_of_run: float
    counted_until_ps: float
    t_ps: np.ndarray
    p_exciton: np.ndarray
    p_cavity: np.ndarray
    flux_per_ps: np.ndarray
    detuning_meV: np.ndarray
    notes: tuple


def _check_sweep(sweep, start):
    for name in ("g_ueV", "kappa_out_ueV", "kappa_int_ueV", "gamma_loss_ueV", "width_ueV", "hold_ps",
                 "tau_load_ps"):
        _nonneg(name, getattr(sweep, name))
    for name in ("open_at_ps", "gate_start_ps", "gate_ps", "tail_ps"):
        if getattr(sweep, name) is not None:
            _nonneg(name, getattr(sweep, name))
    _finite("start_meV", sweep.start_meV)
    _finite("end_meV", sweep.end_meV)
    _positive("t_sweep_ps", sweep.t_sweep_ps)
    if sweep.gate_ps is not None and sweep.gate_ps <= 0:
        raise ValueError("gate_ps must be > 0 (the gate has zero length)")
    if sweep.shape not in _SHAPES:
        raise ValueError(f"shape must be one of {_SHAPES}, got {sweep.shape!r}")
    if start not in _STARTS:
        raise ValueError(f"start must be one of {_STARTS}, got {start!r}")


def _detuning_meV(sweep, t):
    """E_X - E_C at run times t (ps)."""
    s = t - sweep.hold_ps
    tr = sweep.t_sweep_ps
    if sweep.shape == "linear":
        frac = np.clip(s / tr, 0.0, 1.0)
    elif sweep.shape == "smooth":
        sigma = 0.8 * tr / (2.0 * 1.2815515655446004)  # 10 to 90 % of a normal CDF spans 2.563 sigma
        frac = 0.5 * (1.0 + erf((s - tr / 2.0) / (np.sqrt(2.0) * sigma)))
    else:
        frac = -np.expm1(-np.clip(s, 0.0, None) / (tr / 2.2))
    return sweep.start_meV + (sweep.end_meV - sweep.start_meV) * frac


def _fraction_inside(edges, lo, hi):
    """Fraction of each time step [edges[n], edges[n+1]] that lies in [lo, hi]."""
    overlap = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
    return np.clip(overlap / np.diff(edges), 0.0, 1.0)


def _node_weights(per_step, dt):
    """Trapezoid weights on the N+1 nodes for a factor that is constant inside each step."""
    w = np.zeros(per_step.size + 1)
    w[:-1] += per_step
    w[1:] += per_step
    return w * dt / 2.0


def _step_propagators(sweep, D_ueV, kappa, shift, dt):
    """Half-step propagators of the system part, one for each distinct (detuning, kappa_out) pair.

    Returns (M, m, index): M[u] acts on the four-component density matrix, m[u] = exp(A* dt/2) on the
    coherence between G and the one-excitation states, and index maps a step to u.
    """
    pairs, index = np.unique(np.stack([D_ueV, kappa], axis=1), axis=0, return_inverse=True)
    n = len(pairs)
    A = np.zeros((n, 2, 2), complex)
    A[:, 0, 0] = -(pairs[:, 1] + sweep.kappa_int_ueV) / (2.0 * HBAR)
    A[:, 1, 1] = -1j * (pairs[:, 0] + shift) / HBAR - (sweep.gamma_loss_ueV + sweep.width_ueV) / (2.0 * HBAR)
    A[:, 0, 1] = A[:, 1, 0] = -1j * sweep.g_ueV / HBAR
    eye = np.eye(2)
    L = (np.einsum("nij,kl->nikjl", A, eye).reshape(n, 4, 4)
         + np.einsum("ij,nkl->nikjl", eye, A.conj()).reshape(n, 4, 4))
    L[:, 3, 3] += sweep.width_ueV / HBAR               # pure dephasing does not remove population
    return expm(L * dt / 2.0), expm(A.conj() * dt / 2.0), index.reshape(-1)


def _overlap_sum(bath, R, weights, m_half, index):
    """2 int dt int_{t' > t} dt' w(t) w(t') |<a^dag(t') a(t)>|^2 by backward recursion.

    Q is a positive matrix of size 2 chi over (bath index, bra b) that collects all later detection times.
    """
    chi = bath.vl.size
    qT = bath.q.transpose(0, 2, 1)
    c = np.kron(bath.vr, [1.0, 0.0])                   # project on b = C
    cc = np.outer(c.conj(), c)
    E = R[:, :, [0, 1]].reshape(len(R), 2 * chi)       # ket C, bra C or X
    N = len(R) - 1
    Q = cc * weights[N]
    total = weights[N] * (E[N].conj() @ (Q / 2.0) @ E[N]).real
    last = -1
    for n in range(N - 1, -1, -1):
        u = index[n]
        if u != last:                                  # constant segments reuse the one-step matrix
            m = m_half[u]
            V = np.kron(qT[0], np.outer(m[:, 0], m[0, :])) + np.kron(qT[1], np.outer(m[:, 1], m[1, :]))
            Vh = V.conj().T
            last = u
        Q = Vh @ Q @ V
        e = E[n]
        total += weights[n] * (e.conj() @ (Q @ e + cc @ e * (weights[n] / 2.0))).real
        Q += cc * weights[n]
    return 2.0 * total


def run(bath: Bath, sweep: Sweep, *, start: str = "load", want_overlap: bool = True) -> SweepResult:
    """One cycle: loading, ramp and emission.

    start: "load" (exciton appears with density exp(-t/tau_load)/tau_load from the start of the run),
    "exciton" (X at t = 0) or "photon" (C at t = 0, for tests). overlap is NaN when want_overlap is False or
    no photon is detected.
    """
    _check_sweep(sweep, start)
    dt = bath.dt_ps
    tail = sweep.tail_ps
    if tail is None:
        tail = min(14.0 * HBAR / sweep.kappa_out_ueV, 1500.0) if sweep.kappa_out_ueV > 0 else 1500.0
    N = int(round((sweep.hold_ps + sweep.t_sweep_ps + tail) / dt))
    if N < 1:
        raise ValueError("t_sweep_ps, hold_ps and tail_ps add up to less than one time step dt_ps")
    edges = np.arange(N + 1) * dt
    D_meV = _detuning_meV(sweep, edges[:-1] + dt / 2.0)

    # output coupling and detection gate, both constant inside a step
    open_at = -np.inf if sweep.open_at_ps is None else sweep.hold_ps + sweep.open_at_ps
    kappa = sweep.kappa_out_ueV * _fraction_inside(edges, open_at, np.inf)
    lo = -np.inf if sweep.gate_start_ps is None else sweep.hold_ps + sweep.gate_start_ps
    hi = np.inf if sweep.gate_ps is None else sweep.hold_ps + (sweep.gate_start_ps or 0.0) + sweep.gate_ps
    gate = _fraction_inside(edges, lo, hi)
    if not np.any(gate > 0):
        raise ValueError("gate_start_ps and gate_ps give a gate of zero length inside the run")

    M_half, m_half, index = _step_propagators(sweep, 1000.0 * D_meV, kappa, bath.polaron_shift_ueV, dt)

    # forward: R[n] is the density matrix, (bath index, j), at time n dt
    chi = bath.vl.size
    qT = bath.q.transpose(0, 2, 1)
    tau = sweep.tau_load_ps
    R = np.zeros((N + 1, chi, 4), complex)
    load = np.zeros(N)
    if start == "photon":
        R[0, :, 0] = bath.vl
    elif start == "exciton" or tau == 0:
        R[0, :, 3] = bath.vl
    else:
        load = np.exp(-edges[:-1] / tau) - np.exp(-edges[1:] / tau)
    for n in range(N):
        MT = M_half[index[n]].T
        r = (R[n] @ MT).T[:, :, None]
        r = np.matmul(qT, r)[:, :, 0].T
        R[n + 1] = r @ MT
        R[n + 1, :, 3] += load[n] * bath.vl
    P = np.einsum("nac,a->nc", R, bath.vr).real
    p_cav, p_x = P[:, 0], P[:, 3]

    total_w = _node_weights(kappa, dt)
    det_w = _node_weights(kappa * gate, dt)
    before_w = _node_weights(kappa * _fraction_inside(edges, -np.inf, lo), dt)
    after_w = _node_weights(kappa * _fraction_inside(edges, hi, np.inf), dt)
    photons = float(det_w @ p_cav) / HBAR
    total = float(total_w @ p_cav) / HBAR

    overlap = float("nan")
    if want_overlap and photons > 0:
        overlap = float(_overlap_sum(bath, R, det_w, m_half, index) / (photons * HBAR) ** 2)

    node_kappa = np.concatenate([kappa[:1], (kappa[1:] + kappa[:-1]) / 2.0, kappa[-1:]])
    counted_until = float(min(hi, edges[-1]) - sweep.hold_ps)
    notes = []
    if sweep.g_ueV * dt / HBAR > 0.2:
        notes.append(f"g dt / hbar = {sweep.g_ueV * dt / HBAR:.2f} exceeds 0.2: reduce dt_ps")
    if bath.info["trace_error"] > 1e-3:
        notes.append(f"bath trace error {bath.info['trace_error']:.1e} exceeds 1e-3")
    if bath.info["coherence_error"] > 5e-3:
        notes.append(f"bath coherence error {bath.info['coherence_error']:.1e} exceeds 5e-3")
    if p_cav[-1] > 0.01 * (total + p_cav[-1]):
        notes.append("more than 1 % of the photons are still in the cavity at the end of the tail")
    if p_x[-1] > 0.01:
        notes.append(f"exciton population {p_x[-1]:.3f} is left at the end of the run: photons after counted_until_ps = "
                     f"{counted_until:.0f} ps (from the start of the ramp) are not counted, and the numbers assume a "
                     "detection window of that length")

    end = min(N, int(round((sweep.hold_ps + sweep.t_sweep_ps) / dt)))
    return SweepResult(overlap=overlap, photons=photons, photons_total=total,
                       p_exciton_end_of_sweep=float(p_x[end]), p_cavity_end_of_sweep=float(p_cav[end]),
                       photons_before_gate=float(before_w @ p_cav) / HBAR,
                       photons_after_gate=float(after_w @ p_cav) / HBAR,
                       p_exciton_end_of_run=float(p_x[-1]), counted_until_ps=counted_until,
                       t_ps=edges, p_exciton=p_x, p_cavity=p_cav, flux_per_ps=node_kappa * p_cav / HBAR,
                       detuning_meV=_detuning_meV(sweep, edges), notes=tuple(notes))


# ------------------------------------------------------------------ small closed forms

def jitter_factor(kappa_ueV, sigma_ps) -> float:
    """Factor by which rms ramp timing jitter sigma reduces the overlap of a cavity-shaped photon [DR]:
    exp(x^2) erfc(x) with x = kappa sigma / hbar."""
    _nonneg("kappa_ueV", kappa_ueV)
    _nonneg("sigma_ps", sigma_ps)
    return float(erfcx(kappa_ueV * sigma_ps / HBAR))


def two_photon_g2(p_one, p_two, photons_per_pair) -> float:
    """g2(0) = 2 p2 b^2 / ((p1 + 2 p2) b)^2 for one or two pairs loaded per cycle, b photons per pair [DR].

    NaN when no photon is emitted.
    """
    _nonneg("p_one", p_one)
    _nonneg("p_two", p_two)
    _nonneg("photons_per_pair", photons_per_pair)
    mean = (p_one + 2.0 * p_two) * photons_per_pair
    if mean <= 0:
        return float("nan")
    return float(2.0 * p_two * photons_per_pair**2 / mean**2)
