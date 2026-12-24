"""Output statistics and run rates of an M-channel photonic chip fed by N imperfect single photons (numpy only).

For 2 <= M <= 12 channels and 1 <= N <= 6 photons, one photon per listed input channel. Probabilities are over
`patterns(m, n)`: sorted tuples of output channels with repetition.

Partial distinguishability [DR]: with internal states phi_i of the photons and S_ij = <phi_j|phi_i> (so phi_i can be
taken as row i of the Cholesky factor L of S = L L^dagger),

    P(s) = 1 / prod_j s_j! * sum_sigma [prod_i S_{i,sigma(i)}] perm(A * conj(A[:, sigma])),   A = U[s][:, inputs].

This is the first-quantised form of the partial-distinguishability sum (Tichy, Phys. Rev. A 91, 022316, 2015;
Shchesnovich, Phys. Rev. A 91, 013844, 2015). A scalar pairwise two-photon overlap M means S_ij = sqrt(M) for i != j,
so that a 50:50 coincidence probability is (1 - M)/2 (Hong, Ou and Mandel, Phys. Rev. Lett. 59, 2044, 1987).

Not included: multiphoton emission (Source.g2 and Chip.dark_per_gate are carried but not used here), and losses
inside the mesh that depend on the path.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial

import numpy as np

_MAX_PHOTONS = 6
_CHUNK = 2000                                 # patterns evaluated together
_TOL = 1e-10


def permanent(A):
    """Permanent of A (..., n, n) by Ryser's formula (H. J. Ryser, Combinatorial Mathematics, 1963)."""
    A = np.asarray(A)
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"A must have shape (..., n, n), got {A.shape}")
    n = A.shape[-1]
    if n == 0:
        return np.ones(A.shape[:-2], dtype=A.dtype)[()]
    subsets = (np.arange(1, 2 ** n)[:, None] >> np.arange(n)) & 1            # (2^n - 1, n)
    sign = (-1.0) ** (n - subsets.sum(axis=1))
    rows = A @ subsets.T.astype(float)                                       # (..., n, 2^n - 1)
    return (np.prod(rows, axis=-2) @ sign)[()]


def haar_unitary(m, rng):
    """Haar-random m x m unitary: QR of a complex Gaussian matrix with the phases of R removed."""
    z = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def _crossings(m):
    """(upper channel) of each crossing of the rectangular mesh, in the order light meets them."""
    return [k for column in range(m) for k in range(column % 2, m - 1, 2)]


def clements_unitary(thetas, phis, m):
    """Rectangular mesh of m(m-1)/2 crossings (Clements et al., Optica 3, 1460, 2016).

    Crossing on channels (k, k+1): [[exp(i phi) cos(theta), -sin(theta)], [exp(i phi) sin(theta), cos(theta)]].
    Columns alternate between k even and k odd. No output phase screen (it does not change photon counts).
    """
    thetas, phis = np.asarray(thetas, float), np.asarray(phis, float)
    ks = _crossings(m)
    if thetas.shape != (len(ks),) or phis.shape != (len(ks),):
        raise ValueError(f"need {len(ks)} thetas and phis for m = {m}")
    U = np.eye(m, dtype=complex)
    for k, th, ph in zip(ks, thetas, phis):
        c, s, e = np.cos(th), np.sin(th), np.exp(1j * ph)
        U[k:k + 2] = np.array([[e * c, -s], [e * s, c]]) @ U[k:k + 2]
    return U


def clements_random(m, rng):
    """(thetas, phis) of a random mesh: theta uniform in [0, pi/2], phi uniform in [0, 2 pi). Not Haar-distributed."""
    size = m * (m - 1) // 2
    return rng.uniform(0.0, np.pi / 2, size), rng.uniform(0.0, 2 * np.pi, size)


def patterns(m, n):
    """All sorted n-tuples of output channels 0..m-1 with repetition, as an integer array (count, n)."""
    out = list(combinations_with_replacement(range(m), n))
    return np.array(out, dtype=int).reshape(len(out), n)


def _check_inputs(U, inputs, overlap):
    U = np.asarray(U, dtype=complex)
    if U.ndim != 2 or U.shape[0] != U.shape[1] or not np.all(np.isfinite(U)):
        raise ValueError("U must be a finite square matrix")
    m = U.shape[0]
    inp = np.asarray(inputs)
    if inp.ndim != 1 or not np.issubdtype(inp.dtype, np.integer):
        raise ValueError("inputs must be a list of channel numbers")
    n = len(inp)
    if not 1 <= n <= _MAX_PHOTONS:
        raise ValueError(f"need 1 to {_MAX_PHOTONS} photons, got {n}")
    if len(set(inp.tolist())) != n or inp.min() < 0 or inp.max() >= m:
        raise ValueError(f"inputs must be distinct channels in 0..{m - 1}")
    if np.ndim(overlap) == 0:
        M = float(overlap)
        if not 0.0 <= M <= 1.0:
            raise ValueError(f"overlap must be in [0, 1], got {M}")
        S = np.full((n, n), np.sqrt(M), dtype=complex)
        np.fill_diagonal(S, 1.0)
    else:
        S = np.asarray(overlap, dtype=complex)
        if S.shape != (n, n):
            raise ValueError(f"overlap matrix must be {n} x {n}")
        if not np.allclose(S, S.conj().T, rtol=0, atol=_TOL) or not np.allclose(np.diag(S), 1.0, rtol=0, atol=_TOL):
            raise ValueError("overlap matrix must be Hermitian with unit diagonal")
        if np.linalg.eigvalsh(S).min() < -_TOL:
            raise ValueError("overlap matrix must be positive semidefinite")
    return U, inp, S


def output_distribution(U, inputs, overlap):
    """Probabilities over patterns(m, n), one photon in each channel of `inputs`.

    `overlap`: the pairwise two-photon overlap M in [0, 1], or the n x n matrix S of amplitude overlaps
    (module docstring for the index order).
    """
    U, inp, S = _check_inputs(U, inputs, overlap)
    m, n = U.shape[0], len(inp)
    pats = patterns(m, n)
    # The terms of sigma and of its inverse are complex conjugates, so one of each pair is evaluated [DR].
    terms = []
    for sigma in permutations(range(n)):
        inverse = tuple(int(i) for i in np.argsort(sigma))
        weight = np.prod(S[np.arange(n), list(sigma)])
        if sigma <= inverse and weight != 0:
            terms.append((list(sigma), weight * (1.0 if sigma == inverse else 2.0)))
    norm = np.array([np.prod([factorial(int(c)) for c in np.bincount(s)]) for s in pats], dtype=float)
    P = np.zeros(len(pats))
    cols = U[:, inp]
    for start in range(0, len(pats), _CHUNK):
        A = cols[pats[start:start + _CHUNK]]                                 # (chunk, n, n)
        for sigma, weight in terms:
            P[start:start + _CHUNK] += np.real(weight * permanent(A * A[:, :, sigma].conj()))
    return P / norm


def _transmissions(eta, m, name):
    eta = np.asarray(eta, float)
    if eta.shape not in ((), (m,)):
        raise ValueError(f"{name} must be a scalar or have one value per channel")
    if not np.all((eta >= 0.0) & (eta <= 1.0)):
        raise ValueError(f"{name} must be in [0, 1]")
    return np.broadcast_to(eta, (m,))


def lossy_distribution(U, inputs, overlap, eta_in, eta_out):
    """{sorted tuple of channels with detected photons: probability}, over 0..n detected photons.

    `eta_in` and `eta_out` are transmissions before and after U: a scalar or one value per channel (eta_in is indexed
    by input channel number). Exact: sum over the subsets of photons that survive the input, then binomial thinning at
    the outputs.
    """
    U, inp, S = _check_inputs(U, inputs, overlap)
    m, n = U.shape[0], len(inp)
    a, b = _transmissions(eta_in, m, "eta_in"), _transmissions(eta_out, m, "eta_out")
    out = {}
    for size in range(n + 1):
        for kept in combinations(range(n), size):
            w = float(np.prod([a[inp[i]] if i in kept else 1.0 - a[inp[i]] for i in range(n)]))
            if w == 0.0:
                continue
            if not kept:
                out[()] = out.get((), 0.0) + w
                continue
            idx = list(kept)
            P = output_distribution(U, inp[idx], S[np.ix_(idx, idx)])
            for s, p in zip(patterns(m, size).tolist(), P.tolist()):
                for seen in product((True, False), repeat=size):
                    f = w * p
                    for c, d in zip(s, seen):
                        f *= b[c] if d else 1.0 - b[c]
                    if f != 0.0:
                        key = tuple(c for c, d in zip(s, seen) if d)
                        out[key] = out.get(key, 0.0) + float(f)
    return out


def click_patterns(dist, m):
    """{sorted tuple with repetition: p} -> {frozenset of channels whose on/off detector clicks: p}."""
    out = {}
    for key, p in dist.items():
        clicks = frozenset(int(c) for c in key)
        if clicks and not 0 <= min(clicks) <= max(clicks) < m:
            raise ValueError(f"channel outside 0..{m - 1} in {key}")
        out[clicks] = out.get(clicks, 0.0) + p
    return out


@dataclass(frozen=True)
class Source:
    photons: float                            # per cycle at the source output
    overlap: float                            # pairwise two-photon overlap M
    g2: float
    clock_Hz: float


@dataclass(frozen=True)
class Chip:
    channels: int
    transmission: float
    detector: float                           # efficiency
    dark_per_gate: float
    number_resolving: bool


def _distinct_fraction(distribution, m, n):
    """Probability of n different channels among runs with n photons."""
    if distribution is None:
        return comb(m, n) / comb(m + n - 1, n)
    if isinstance(distribution, dict):
        items = [(k, p) for k, p in distribution.items() if len(k) == n]
        if any(isinstance(k, frozenset) for k in distribution):
            raise ValueError("click patterns have lost the photon number; pass patterns with repetition")
    else:
        P = np.asarray(distribution, float)
        pats = patterns(m, n)
        if P.shape != (len(pats),):
            raise ValueError(f"distribution must have {len(pats)} entries, one per patterns({m}, {n})")
        items = list(zip(map(tuple, pats.tolist()), P.tolist()))
    total = sum(p for _, p in items)
    if not total > 0:
        raise ValueError("distribution has no weight on n-photon patterns")
    return sum(p for k, p in items if len(set(k)) == n) / total


def run_rates(source, chip, n, feed, extra_transmission=1.0, distribution=None):
    """Complete runs (all n photons detected) per second.

    With t = extra_transmission * chip.transmission * chip.detector and p = source.photons:
    "passive"  one source, a 1-to-n splitter and n delays: clock (p t / n)^n
    "switched" one source and an active demultiplexer: (clock / n) (p t)^n
    "sources"  n sources: clock (p t)^n

    Returns a float if chip.number_resolving. Otherwise returns (rate, rate_distinct), rate_distinct counting only runs
    with n different output channels: the fraction is taken from `distribution` (an array over patterns(channels, n), or
    a dict keyed by sorted channel tuples) when one is given, and otherwise is the average over Haar-random meshes for
    identical photons, C(m, n) / C(m+n-1, n).
    """
    if not 1 <= n <= min(_MAX_PHOTONS, chip.channels):
        raise ValueError(f"n must be between 1 and min({_MAX_PHOTONS}, channels), got {n}")
    values = (source.photons, chip.transmission, chip.detector, extra_transmission)
    if not all(0.0 <= v <= 1.0 for v in values) or not source.clock_Hz > 0:
        raise ValueError("photons and transmissions must be in [0, 1] and the clock positive")
    pt = source.photons * extra_transmission * chip.transmission * chip.detector
    if feed == "passive":
        rate = source.clock_Hz * (pt / n) ** n
    elif feed == "switched":
        rate = source.clock_Hz / n * pt ** n
    elif feed == "sources":
        rate = source.clock_Hz * pt ** n
    else:
        raise ValueError(f"unknown feed {feed!r}")
    if chip.number_resolving:
        return rate
    return rate, rate * _distinct_fraction(distribution, chip.channels, n)


def _aligned(*dists):
    """Arrays over the union of the keys (dicts) or the arrays themselves."""
    if all(isinstance(d, dict) for d in dists):
        keys = list(dict.fromkeys(k for d in dists for k in d))
        return [np.array([d.get(k, 0.0) for k in keys], float) for d in dists]
    arrays = [np.asarray(d, float) for d in dists]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("distributions must be all dicts or arrays of one shape")
    return arrays


def compare(p, q):
    """{"tv": total variation distance, "chernoff": max over a in 0, 0.02, ..., 1 of -ln sum p^a q^(1-a)}.

    The Chernoff sum runs over the outcomes that both distributions can give.
    """
    p, q = _aligned(p, q)
    tv = 0.5 * float(np.abs(p - q).sum())
    both = (p > 0) & (q > 0)
    if not both.any():
        return {"tv": tv, "chernoff": float("inf")}
    best = max(-np.log(np.sum(p[both] ** a * q[both] ** (1.0 - a))) for a in np.linspace(0.0, 1.0, 51))
    return {"tv": tv, "chernoff": max(0.0, float(best))}


def runs_5sigma(p_true, p_a, p_b):
    """Runs for the summed ln(p_a / p_b), sampled from p_true, to stand 5 standard deviations above zero."""
    t, a, b = _aligned(p_true, p_a, p_b)
    seen = t > 0
    if np.any(a[seen] <= 0) or np.any(b[seen] <= 0):
        raise ValueError("p_a and p_b must be positive wherever p_true is")
    t = t[seen] / t[seen].sum()
    ratio = np.log(a[seen] / b[seen])
    mean = float(t @ ratio)
    if not mean > 0:
        raise ValueError(f"mean log ratio is not positive ({mean})")
    return 25.0 * float(t @ (ratio - mean) ** 2) / mean ** 2
