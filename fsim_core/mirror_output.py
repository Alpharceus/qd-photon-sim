"""Output of the store through an arm that ends in a mirror: the light running in the arm, the partial mirror on the
chip side, the electrical switching of the arm's phase, and the photon that leaves it.

The store sits beside a guide. One side of the guide ends in a mirror after an arm whose phase electrons switch; the
other side leads to the chip through a partial mirror. This is a calculation for a device nobody has made [A]; nothing
here is measured. No laser.

Amplitudes, with k = sqrt(G0 / 2 hbar) and s the field of the store [DR]:

    r(t) = sqrt(1 - A) exp(i phi) a(t - tau)          wave back from the arm
    b = r + k s                                       wave to the chip side
    c = rc exp(i pc) b                                reflected by the partial mirror, after its short run
    a = c + k s                                       wave into the arm
    ds/dt = -(loss / 2 hbar + k^2) s - k (r + c)      light to the chip: sqrt(1 - rc^2) b

Closed: phi = pi plus the static setting that makes the steady leak smallest. Open: phi is smaller by pi * swing.
phi and the loss of the arm act on the wave as it returns, with phi of that moment. An arm whose phase is switched
along its whole length would act with the mean over the round trip, which is about tau / 2 later.

One time step of the guide is an exact unitary exchange of the store with the two waves that pass it, followed by a
shift of the delay line, so energy is conserved to rounding. The dot (emission) is the density matrix of the hole in
the dot, the store and the guide; its overlap is that of two photons of independent cycles (quantum regression).

The time step is the one nearest to dt that divides the round trip. The run to the partial mirror is rounded to
whole steps.

Source.line_move_ueV moves the line of the dot off the store after the step, as the gate does when it goes to its
open level: from the end of the step on it lies line_move_ueV (1 - exp(-(t - step_ps) / move_ps)) from the store [DR].
A line that has moved takes the light in the store back less.

shut_ps and close_ps of an output close it again: the drive (the width of a plain output) goes back in a ramp of close_ps
that starts shut_ps after the opening [DR]. shut_ps = 0: it stays open.

Units: ueV, ps; couplings and widths in ueV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

HBAR = 658.2119569                       # ueV ps
_DT_PS = 0.25                            # ps, time step
_PASS_PS = 2.0                           # ps [A: numerical], five of them and of the feed follow a closed output
_TAIL_PS = (100.0, 1500.0)               # [A: numerical] light is followed 10 hbar / width past the ramp, within these


def _finite(name, value):
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def _positive(name, value):
    _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def _nonneg(name, value):
    _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


# ------------------------------------------------------------------ inputs

@dataclass(frozen=True)
class MirrorArm:
    """coupling_ueV: width G0 of the store into the guide, both directions together. round_trip_ps: tau of the arm.
    loss: share A of the light lost on one round trip. swing: change of the phase between closed and open in units of
    pi. chip_mirror, chip_phase: amplitude and phase of the partial mirror on the chip side, chip_round_trip_ps the run
    from the store to it and back. ramp_ps: time in which the drive changes the phase, feed_ps: time constant of the
    drive (0: none). phase_error_deg: error of the phase in both states."""
    coupling_ueV: float
    round_trip_ps: float
    loss: float
    swing: float
    chip_mirror: float = 0.0
    chip_phase: float = 0.0
    chip_round_trip_ps: float = 1.0
    ramp_ps: float = 50.0
    feed_ps: float = 0.0
    phase_error_deg: float = 0.0
    shut_ps: float = 0.0
    close_ps: float = 0.0

    def __post_init__(self):
        for name in ("coupling_ueV", "round_trip_ps", "chip_round_trip_ps"):
            _positive(name, getattr(self, name))
        for name in ("loss", "swing", "chip_mirror", "ramp_ps", "feed_ps", "shut_ps", "close_ps"):
            _nonneg(name, getattr(self, name))
        for name in ("chip_phase", "phase_error_deg"):
            _finite(name, getattr(self, name))
        for name in ("loss", "chip_mirror"):
            if not getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be below 1, got {getattr(self, name)}")


@dataclass(frozen=True)
class PlainOutput:
    """An output without run time: a width that ramps from leak_ueV to width_ueV. share: part of the light that leaves
    the store which reaches the chip."""
    width_ueV: float
    leak_ueV: float = 0.0
    share: float = 1.0
    ramp_ps: float = 50.0
    feed_ps: float = 0.0
    shut_ps: float = 0.0
    close_ps: float = 0.0

    def __post_init__(self):
        _positive("width_ueV", self.width_ueV)
        for name in ("leak_ueV", "share", "ramp_ps", "feed_ps", "shut_ps", "close_ps"):
            _nonneg(name, getattr(self, name))


@dataclass(frozen=True)
class Source:
    """The dot and the clock. g_ueV: coupling of the dot to the store (the line used has g / sqrt 2). refill_ps: time
    in which the electron place is filled again, after which the light cannot return. start_ps: start of the opening
    relative to the end of the step, negative before it. loss_ueV: loss of the store. lifetime_ps: 0 = no decay.
    line_move_ueV: line of the dot minus the store long after the step, reached with the time constant move_ps after the
    end of the step (0: at once)."""
    hop_ps: float
    g_ueV: float
    linewidth_ueV: float
    refill_ps: float
    step_ps: float
    start_ps: float
    loss_ueV: float
    lifetime_ps: float = 0.0
    line_move_ueV: float = 0.0
    move_ps: float = 0.0

    def __post_init__(self):
        for name in ("hop_ps", "g_ueV", "refill_ps", "step_ps"):
            _positive(name, getattr(self, name))
        for name in ("linewidth_ueV", "loss_ueV", "lifetime_ps", "move_ps"):
            _nonneg(name, getattr(self, name))
        for name in ("start_ps", "line_move_ueV"):
            _finite(name, getattr(self, name))


@dataclass(frozen=True)
class Closed:
    leak_ueV: float             # light that reaches the chip
    added_loss_ueV: float       # loss of the arm seen by the store
    share: float                # part of the light that sits in the store
    bias_rad: float             # static setting of the phase


@dataclass(frozen=True)
class Opened:
    width_ueV: float            # hbar over the time the light stays in the store
    share: float                # part of the light that reaches the chip


@dataclass(frozen=True)
class Emission:
    photons: float              # light to the chip per cycle
    overlap: float              # of two such photons
    early: float                # share of the light that leaves before the opening starts


@dataclass(frozen=True)
class Correction:
    photon_ratio: float         # arm over the plain output with the same width, share, leak and added loss
    overlap_ratio: float
    early: float                # of the arm


# ------------------------------------------------------------------ one step of the guide

def _step(arm, dt):
    """The time step nearest to dt that goes a whole number of times into the round trip, so that the delay is exact."""
    _positive("dt", dt)
    return arm.round_trip_ps / max(int(round(arm.round_trip_ps / dt)), 1)


def _guide(arm, dt):
    """(M, o): step of (store, returning wave, arm bins, chip bins) without phase and loss of the arm, and the
    amplitude that reaches the chip in that step. Column 1 of both takes the factor of the arm."""
    _positive("dt", dt)
    if arm.round_trip_ps < 2.0 * dt:
        raise ValueError(f"round_trip_ps must be at least two time steps ({2.0 * dt:g} ps), got {arm.round_trip_ps:g}")
    m = max(int(round(arm.round_trip_ps / dt)) - 1, 1)      # with the returning wave: a delay of m + 1 steps
    mc = max(int(round(arm.chip_round_trip_ps / dt)), 1) if arm.chip_mirror else 0
    n = 2 + m + mc
    th = math.sqrt(arm.coupling_ueV * dt / HBAR)
    c, si = math.cos(th), math.sin(th)
    I = np.eye(n)
    store, back = I[0], I[1]
    far = I[n - 1] if mc else np.zeros(n)                   # wave that comes back from the partial mirror
    bright, dark = (back + far) / math.sqrt(2.0), (back - far) / math.sqrt(2.0)
    store1, bright1 = c * store - si * bright, c * bright + si * store
    to_chip, to_arm = (bright1 + dark) / math.sqrt(2.0), (bright1 - dark) / math.sqrt(2.0)
    M = np.zeros((n, n), complex)
    M[0] = store1
    M[1] = I[2 + m - 1]
    M[2] = to_arm
    M[3:2 + m] = I[2:1 + m]
    if mc:
        M[2 + m] = arm.chip_mirror * np.exp(1j * arm.chip_phase) * to_chip
        M[3 + m:n] = I[2 + m:n - 1]
    return M, math.sqrt(1.0 - arm.chip_mirror**2) * to_chip.astype(complex)


def _arm_factor(arm, phi):
    """Factor on the returning wave at the phase phi (scalar or array)."""
    return np.exp(1j * np.asarray(phi)) * math.sqrt(1.0 - arm.loss)


def _closed_step(arm, bias, loss_ueV, dt, guide):
    M, o = (x.copy() for x in guide)
    d = _arm_factor(arm, math.pi + math.radians(arm.phase_error_deg) + bias)
    M[:, 1] *= d
    o[1] *= d
    h = np.ones(len(o))
    h[0] = math.exp(-loss_ueV * dt / 4.0 / HBAR)
    return h[:, None] * M * h[None, :], o * h


@lru_cache(maxsize=64)
def closed(arm: MirrorArm, loss_ueV: float, dt: float = _DT_PS) -> Closed:
    """The long-lived state of the closed store; the static setting of the phase is found for an arm without error."""
    _nonneg("loss_ueV", loss_ueV)
    dt = _step(arm, dt)
    guide = _guide(arm, dt)

    def state(bias, a):
        M, o = _closed_step(a, bias, loss_ueV, dt, guide)
        w, v = np.linalg.eig(M)
        part = np.abs(v[0]) ** 2 / np.sum(np.abs(v) ** 2, axis=0)
        i = int(np.argmax(part * (np.abs(w) > 0.9)))
        x = v[:, i] / np.linalg.norm(v[:, i])
        total = -2.0 * math.log(abs(w[i])) * HBAR / dt
        leak = abs(o @ x) ** 2 * HBAR / dt
        return leak, total - leak - loss_ueV, abs(x[0]) ** 2

    true = replace(arm, phase_error_deg=0.0)
    leak_of = lambda b: state(b, true)[0]                                    # noqa: E731
    bias = min(np.linspace(-math.pi, math.pi, 73), key=leak_of)
    for width in (0.05, 0.012, 0.003):
        bias = min(bias + np.linspace(-2.0, 2.0, 9) * width, key=leak_of)
    leak, added, share = state(bias, arm)
    return Closed(leak_ueV=float(leak), added_loss_ueV=float(added), share=float(share), bias_rad=float(bias))


def _sum_of_powers(M, E):
    """sum over n >= 0 of (M^n)^dagger E M^n, by doubling."""
    Q, P = E.astype(complex), M
    for _ in range(40):
        Q = Q + P.conj().T @ Q @ P
        P = P @ P
        if np.abs(P).max() < 1e-12:
            return Q
    raise ValueError("the light does not leave the open store: no width can be given")


@lru_cache(maxsize=64)
def opened(arm: MirrorArm, dt: float = _DT_PS) -> Opened:
    """A photon put into the open store, no other loss: width and share of it that reaches the chip."""
    dt = _step(arm, dt)
    M, o = _guide(arm, dt)
    bias = closed(arm, 0.0, dt).bias_rad
    d = _arm_factor(arm, math.pi * (1.0 - arm.swing) + math.radians(arm.phase_error_deg) + bias)
    M[:, 1] *= d
    o[1] *= d
    E = np.zeros(M.shape)
    E[0, 0] = 1.0
    time_ps = (_sum_of_powers(M, E)[0, 0].real - 0.5) * dt            # trapezoidal rule
    share = _sum_of_powers(M, np.outer(o.conj(), o))[0, 0].real
    return Opened(width_ueV=float(HBAR / time_ps), share=float(share))


def _widths(arm, dt):
    """(share of the swing, width of the store there), the phase taken as steady."""
    guide = _guide(arm, dt)
    bias = closed(arm, 0.0, dt).bias_rad
    part = np.linspace(0.0, 1.0, 41)                        # of the swing
    width = np.zeros(len(part))
    for i, q in enumerate(part):
        M = guide[0].copy()
        M[:, 1] *= _arm_factor(arm, math.pi * (1.0 - arm.swing * q) + math.radians(arm.phase_error_deg) + bias)
        total = -2.0 * math.log(np.abs(np.linalg.eigvals(M)).max()) * HBAR / dt
        if total > 1e-6:
            E = np.zeros(M.shape)
            E[0, 0] = 1.0
            width[i] = HBAR / ((_sum_of_powers(M, E)[0, 0].real - 0.5) * dt)
    return part, width


@lru_cache(maxsize=64)
def held_open(arm: MirrorArm, dt: float = _DT_PS) -> float:
    """Time in ps that the store still counts as open once the drive goes back in the ramp and feed of the opening: the
    integral of width / open width from the start of that ramp [DR]."""
    part, width = _widths(arm, _step(arm, dt))
    t = np.linspace(0.0, arm.ramp_ps + 12.0 * arm.feed_ps, 6001)
    return float(np.trapezoid(np.interp(_closed_part(t, arm.ramp_ps, arm.feed_ps), part, width) / width[-1], t))


@lru_cache(maxsize=64)
def opening(arm: MirrorArm, dt: float = _DT_PS) -> tuple:
    """(delay_ps, rise_ps): the straight ramp of a width that takes as long from 10 % to 90 % of the open width as the arm
    and holds the light back by the same time in all, the integral of 1 - width / open width. The width grows slowly at first while the phase turns, so the store opens later and faster than the drive ramps.
    Width of the store at each phase as in opened(), the phase taken as steady [DR]."""
    part, width = _widths(arm, _step(arm, dt))
    if arm.ramp_ps <= 0.0 and arm.feed_ps <= 0.0:
        return 0.0, 0.0
    t = np.linspace(0.0, arm.ramp_ps + 12.0 * arm.feed_ps, 6001)
    w = np.interp(1.0 - _closed_part(t, arm.ramp_ps, arm.feed_ps), part, width)
    first, last = (float(t[np.argmax(w >= s * width[-1])]) for s in (0.1, 0.9))
    rise = max((last - first) / 0.8, 0.0)
    held = float(np.trapezoid(1.0 - w / width[-1], t))
    return max(held - 0.5 * rise, 0.0), rise


# ------------------------------------------------------------------ the photon

def _closed_part(x, ramp_ps, feed_ps):
    """1 closed, 0 open at x ps after the start of the opening: a linear ramp that passes a feed of time constant
    feed_ps."""
    if ramp_ps <= 0.0:
        if feed_ps <= 0.0:
            return np.where(x > 0.0, 0.0, 1.0)
        return np.exp(-np.maximum(x, 0.0) / feed_ps)
    if feed_ps <= 0.0:
        return np.clip(1.0 - x / ramp_ps, 0.0, 1.0)

    def f(q):
        q = np.maximum(q, 0.0)
        return (q + feed_ps * np.expm1(-q / feed_ps)) / ramp_ps

    return 1.0 - (f(x) - f(x - ramp_ps))


def _end_ps(source, ramp_ps, feed_ps, width_ueV):
    tail = min(max(10.0 * HBAR / (width_ueV + source.loss_ueV), _TAIL_PS[0]), _TAIL_PS[1])
    return source.step_ps + max(source.start_ps, 0.0) + ramp_ps + 5.0 * feed_ps + tail


def _half_dot(source, dt):
    """Half a step of the dot and the store: coupling g / sqrt 2, decay of the dot, loss of the store."""
    decay = HBAR / source.lifetime_ps if source.lifetime_ps > 0.0 else 0.0
    g = source.g_ueV / math.sqrt(2.0)
    return expm(np.array([[-0.5 * decay, -1j * g], [-1j * g, -0.5 * source.loss_ueV]]) * dt / 2.0 / HBAR)


def _half_dot_moved(source, dt, t):
    """_half_dot at each of the times t, shape (len(t), 2, 2), with the line of the dot moved off the store after the
    step: exp of [[-decay/2 - i d(t), -i g'], [-i g', -loss/2]] dt/2 / hbar with g' = g / sqrt 2, in closed form:
    exp(m) (cosh q + (M - m) sinh(q) / q), m the mean of the diagonal of M and q^2 = half its difference squared plus
    the coupling squared [DR]."""
    after = np.maximum(t - source.step_ps, 0.0)
    if source.move_ps > 0.0:
        d = -source.line_move_ueV * np.expm1(-after / source.move_ps)
    else:
        d = np.where(after > 0.0, source.line_move_ueV, 0.0)
    decay = HBAR / source.lifetime_ps if source.lifetime_ps > 0.0 else 0.0
    tau = dt / 2.0 / HBAR
    a = (-0.5 * decay - 1j * d) * tau
    c = -0.5 * source.loss_ueV * tau
    b = -1j * source.g_ueV / math.sqrt(2.0) * tau
    m, half = 0.5 * (a + c), 0.5 * (a - c)
    q = np.sqrt(half**2 + b**2)
    sinc = np.where(np.abs(q) < 1e-12, 1.0, np.sinh(q) / np.where(q == 0.0, 1.0, q))
    A = np.empty((len(t), 2, 2), complex)
    A[:, 0, 0] = np.cosh(q) + half * sinc
    A[:, 1, 1] = np.cosh(q) - half * sinc
    A[:, 0, 1] = A[:, 1, 0] = b * sinc
    return np.exp(m)[:, None, None] * A


def _photon(source, t, U, Um, o0, o1, dt):
    """(photons, overlap, early share). Per step i: U[i] acts on (hole in the dot, guide) while the electron place is
    empty, Um[i] on the guide once it is filled; o0[i], o1[i] give the amplitude that reaches the chip."""
    N, n = len(t), Um.shape[1]
    keep = math.exp(-dt / 2.0 / source.refill_ps)           # no refill in half a step
    coh = math.exp(-source.linewidth_ueV / 2.0 * dt / 2.0 / HBAR)
    f = np.ones((n + 1, n + 1))                             # half a step of refill and dephasing on R0
    f[1:, 1:] = keep
    f[0, 1:] = f[1:, 0] = coh * math.sqrt(keep)
    f[0, 0] = 1.0
    waiting = 1.0                                           # hole still in the injector
    R0, R1 = np.zeros((n + 1, n + 1), complex), np.zeros((n, n), complex)
    out = np.zeros(N)
    V = np.zeros((N, 2 * n + 1), complex)

    def refill(R0, R1):
        return f * R0, R1 + (1.0 - keep) * R0[1:, 1:]

    for i in range(N):
        part = min(max((source.step_ps - i * dt) / dt, 0.0), 1.0)      # of this time step that lies in the step
        h = -math.expm1(-part * dt / 2.0 / source.hop_ps)
        R0[0, 0] += waiting * h
        waiting -= waiting * h
        R0, R1 = refill(R0, R1)
        V[i, :n + 1] = R0 @ o0[i].conj()
        V[i, n + 1:] = R1 @ o1[i].conj()
        out[i] = (o0[i] @ V[i, :n + 1] + o1[i] @ V[i, n + 1:]).real
        R0 = U[i] @ R0 @ U[i].conj().T
        R1 = Um[i] @ R1 @ Um[i].conj().T
        R0, R1 = refill(R0, R1)
        R0[0, 0] += waiting * h
        waiting -= waiting * h

    # the same half step acts on the pair (V0, V1) of the two-time function; summed backwards over the second time
    H = np.zeros((2 * n + 1, 2 * n + 1))
    H[0, 0] = coh * math.sqrt(keep)
    k = np.arange(1, n + 1)
    H[k, k] = keep
    H[n + k, k] = 1.0 - keep
    H[n + k, n + k] = 1.0
    Q = np.zeros_like(H, dtype=complex)
    A = np.zeros_like(Q)
    later = 0.0
    for i in range(N - 1, -1, -1):
        A[:n + 1, :n + 1] = U[i]
        A[n + 1:, n + 1:] = Um[i]
        AH = H @ A
        M = AH.conj().T @ Q @ AH
        later += (V[i].conj() @ M @ V[i]).real
        row = np.concatenate([o0[i], o1[i]])
        Q = H.T @ (M + np.outer(row.conj(), row)) @ H

    photons = float(out.sum())
    if not photons > 0.0:
        raise ValueError("no light reaches the chip")
    overlap = (2.0 * later + float(out @ out)) / photons**2
    early = float(out[t < source.step_ps + source.start_ps].sum()) / photons
    return Emission(photons=photons, overlap=float(overlap), early=early)


def emission(output, source: Source, dt: float = _DT_PS, end_ps: float = None) -> Emission:
    """The photon of one cycle through a MirrorArm or a PlainOutput. end_ps: time up to which the light is followed."""
    if not isinstance(source, Source):
        raise ValueError(f"source must be a Source, got {type(source).__name__}")
    _positive("dt", dt)
    plain = isinstance(output, PlainOutput)
    if not plain and not isinstance(output, MirrorArm):
        raise ValueError(f"output must be a MirrorArm or a PlainOutput, got {type(output).__name__}")
    if not plain:
        dt = _step(output, dt)
    if end_ps is None:
        width = output.width_ueV if plain else opened(output, dt).width_ueV
        end_ps = _end_ps(source, output.ramp_ps, output.feed_ps, width)
    N = int(round(end_ps / dt))
    t = (np.arange(N) + 0.5) * dt
    y = _closed_part(t - source.step_ps - source.start_ps, output.ramp_ps, output.feed_ps)
    if output.shut_ps > 0.0:
        back = _closed_part(t - source.step_ps - source.start_ps - output.shut_ps, output.close_ps, output.feed_ps)
        y = np.clip(y + 1.0 - back, 0.0, 1.0)
    moved = source.line_move_ueV != 0.0
    A2 = _half_dot_moved(source, dt, t) if moved else _half_dot(source, dt)       # moved: one per time step
    es = math.exp(-source.loss_ueV * dt / 4.0 / HBAR)
    if plain:
        kappa = output.width_ueV + (output.leak_ueV - output.width_ueV) * y
        d = np.exp(-kappa * dt / 2.0 / HBAR)
        amp = np.sqrt(-np.expm1(-kappa * dt / HBAR))
        if moved:
            U = A2[:, :, :1] * A2[:, :1, :] + d[:, None, None] * (A2[:, :, 1:] * A2[:, 1:, :])
            o0 = amp[:, None] * A2[:, 1]
        else:
            U = np.outer(A2[:, 0], A2[0]) + d[:, None, None] * np.outer(A2[:, 1], A2[1])
            o0 = amp[:, None] * A2[1]
        Um = (es**2 * d)[:, None, None].astype(complex)
        o1 = (es * amp)[:, None].astype(complex)
        e = _photon(source, t, U, Um, o0, o1, dt)
        return replace(e, photons=e.photons * output.share)
    M, o = _guide(output, dt)
    n = len(o)
    bias = closed(output, source.loss_ueV, dt).bias_rad
    phi = math.pi * (1.0 - output.swing * (1.0 - y)) + math.radians(output.phase_error_deg) + bias
    d = np.ones((N, n), complex)
    d[:, 1] = _arm_factor(output, phi)
    whole = np.eye(n + 1, dtype=complex)
    whole[1:, 1:] = M
    h = np.ones(n)
    h[0] = es
    # the returning wave is not touched by the half steps of the dot and the store, so its factor can be applied last
    d1 = np.concatenate([np.ones((N, 1)), d], axis=1)
    out = np.concatenate([[0.0], o])
    if moved:                                       # the half steps act on the first two rows and columns only
        U = np.tile(whole, (N, 1, 1))
        U[:, :, :2] = U[:, :, :2] @ A2
        U[:, :2, :] = A2 @ U[:, :2, :]
        U *= d1[:, None, :]
        o0 = np.tile(out, (N, 1))
        o0[:, :2] = out[:2] @ A2
        o0 *= d1
    else:
        half = np.eye(n + 1, dtype=complex)
        half[:2, :2] = A2
        U = (half @ whole @ half)[None] * d1[:, None, :]
        o0 = (out @ half) * d1
    Um = (h[:, None] * M * h[None, :])[None] * d[:, None, :]
    o1 = (o * h) * d
    return _photon(source, t, U, Um, o0, o1, dt)


def _rounded(x):
    return replace(x, **{q.name: float(f"{getattr(x, q.name):.7g}") for q in fields(x)})


@lru_cache(maxsize=64)
def _correction(arm, source, dt, open_ps, close_ps):
    dt = _step(arm, dt)                                     # the plain output runs on the same step
    c, o = closed(arm, source.loss_ueV, dt), opened(arm, dt)
    end = _end_ps(source, arm.ramp_ps, arm.feed_ps, o.width_ueV)
    # the plain output is the one the cycle simulator has: a straight ramp, here the one of opening()
    delay, rise = opening(arm, dt)
    plain = PlainOutput(width_ueV=o.width_ueV, leak_ueV=c.leak_ueV, share=o.share, ramp_ps=rise)
    if open_ps > 0.0:
        plain = replace(plain, shut_ps=open_ps, close_ps=close_ps)
        back = max(delay + open_ps + 0.5 * close_ps - held_open(arm, dt), 1e-3)
        end = source.step_ps + max(source.start_ps + delay + open_ps + close_ps, 0.0) + 5.0 * (arm.feed_ps + _PASS_PS)
        arm = replace(arm, shut_ps=back, close_ps=arm.ramp_ps)
    mine = emission(arm, source, dt, end)
    theirs = emission(plain, replace(source, start_ps=source.start_ps + delay, g_ueV=source.g_ueV * math.sqrt(c.share),
                                     loss_ueV=source.loss_ueV + max(c.added_loss_ueV, 0.0)), dt, end)
    return Correction(photon_ratio=mine.photons / theirs.photons, overlap_ratio=mine.overlap / theirs.overlap,
                      early=mine.early)


def correction(arm: MirrorArm, source: Source, dt: float = _DT_PS, open_ps: float = 0.0,
               close_ps: float = 0.0) -> Correction:
    """What the run time of the light in the arm and the shape of the opening change against a plain output with the
    width, leak, loss and the straight ramp of opening(). Both runs have the same move of the line of the dot
    (Source.line_move_ueV), so that the ratio does not count light that the dot takes back only because its line stays
    on the store. open_ps, close_ps: the plain output starts to close open_ps after the start of its ramp and takes
    close_ps; 0: it stays open. The drive of the arm then goes back in the ramp of its opening, at the time that holds
    the store open just as long as the plain output [A]."""
    if not isinstance(arm, MirrorArm):
        raise ValueError(f"arm must be a MirrorArm, got {type(arm).__name__}")
    if not isinstance(source, Source):
        raise ValueError(f"source must be a Source, got {type(source).__name__}")
    _nonneg("open_ps", open_ps)
    _nonneg("close_ps", close_ps)
    return _correction(_rounded(arm), _rounded(source), dt, float(open_ps), float(close_ps))