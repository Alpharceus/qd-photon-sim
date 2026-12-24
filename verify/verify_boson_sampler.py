"""Checks of fsim_core/boson_sampler.py (M-channel chip fed by N imperfect single photons).

Each check compares with a closed form or with a calculation built here. Exit 0 iff every check passes.

Run:  python verify/verify_boson_sampler.py
"""
from __future__ import annotations

import os
import sys
from itertools import permutations, product
from math import comb, factorial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402

from fsim_core import boson_sampler as bs                      # noqa: E402

_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def brute_permanent(A):
    return sum(np.prod([A[i, s[i]] for i in range(len(A))]) for s in permutations(range(len(A))))


def gram(n, rng):
    """Complex overlap matrix of n random unit vectors."""
    v = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    v = v + 3.0                                                              # keeps the overlaps large
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v @ v.conj().T


def first_quantised(U, inputs, S):
    """Probabilities over patterns(m, n) from explicit state vectors in (channel x internal)^n."""
    m, n = U.shape[0], len(inputs)
    phi = np.linalg.cholesky(S)                                              # phi_i = row i, S_ij = <phi_j|phi_i>
    photons = [np.kron(np.eye(m)[k], phi[i]) for i, k in enumerate(inputs)]
    psi = 0
    for order in permutations(range(n)):
        term = np.ones(1)
        for i in order:
            term = np.kron(term, photons[i])
        psi = psi + term
    psi = psi / np.sqrt(factorial(n))                                        # distinct input channels
    V = np.kron(U, np.eye(n))
    W = np.ones((1, 1))
    for _ in range(n):
        W = np.kron(W, V)
    prob = np.abs(W @ psi).reshape((m, n) * n) ** 2
    prob = prob.sum(axis=tuple(range(1, 2 * n, 2)))                          # trace over the internal states
    return np.array([sum(prob[t] for t in set(permutations(s))) for s in map(tuple, bs.patterns(m, n).tolist())])


def mixer(size, a, b, eta):
    """Beam splitter that passes mode a with transmission eta and sends the rest to the empty mode b."""
    B = np.eye(size, dtype=complex)
    t, r = np.sqrt(eta), np.sqrt(1.0 - eta)
    B[np.ix_([a, b], [a, b])] = [[t, -r], [r, t]]
    return B


rng = np.random.default_rng(20261224)

# ------------------------------------------------------------------ 1. permanent
worst = 0.0
for n in range(1, 6):
    A = rng.standard_normal((3, n, n)) + 1j * rng.standard_normal((3, n, n))
    worst = max(worst, *(abs(bs.permanent(A)[k] - brute_permanent(A[k])) for k in range(3)),
                abs(bs.permanent(A[0]) - brute_permanent(A[0])))
check("1. permanent equals brute force, n = 1..5, with batch axes (1e-10)", worst < 1e-10, f"{worst:.1e}")

# ------------------------------------------------------------------ 2. Hong-Ou-Mandel
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
worst = max(abs(bs.output_distribution(H, [0, 1], M)[1] - (1 - M) / 2) for M in (0.0, 0.5, 0.96, 1.0))
check("2. 50:50 coincidence = (1 - M)/2 for M = 0, 0.5, 0.96, 1", worst < 1e-12, f"{worst:.1e}")

# ------------------------------------------------------------------ 3. normalisation
U8 = bs.haar_unitary(8, rng)
worst, low = 0.0, 0.0
for n in range(2, 6):
    for M in (0.0, 0.9, 1.0):
        P = bs.output_distribution(U8, list(range(n)), M)
        worst, low = max(worst, abs(P.sum() - 1.0)), min(low, P.min())
check("3. m = 8, n = 2..5, M = 0, 0.9, 1: sum 1 (1e-10), values >= -1e-12", worst < 1e-10 and low > -1e-12,
      f"sum {worst:.1e}, min {low:.1e}")

# ------------------------------------------------------------------ 4. limits
worst = 0.0
for n in (2, 3, 4):
    inp = list(range(1, n + 1))
    Ps = bs.patterns(6, n)
    U = bs.haar_unitary(6, rng)
    norm = np.array([np.prod([factorial(int(c)) for c in np.bincount(s)]) for s in Ps])
    A = [U[s][:, inp] for s in Ps]
    same = np.array([abs(brute_permanent(a)) ** 2 for a in A]) / norm
    dist = np.array([brute_permanent(np.abs(a) ** 2) for a in A]) / norm
    worst = max(worst, np.abs(bs.output_distribution(U, inp, 1.0) - same).max(),
                np.abs(bs.output_distribution(U, inp, 0.0) - dist).max())
check("4. M = 1 is |perm A|^2 / prod s!, M = 0 is perm |A|^2 / prod s!", worst < 1e-12, f"{worst:.1e}")

# ------------------------------------------------------------------ 5. complex overlap matrix
U3, S3 = bs.haar_unitary(3, rng), gram(3, rng)
want = first_quantised(U3, [0, 1, 2], S3)
err = np.abs(bs.output_distribution(U3, [0, 1, 2], S3) - want).max()
swapped = np.abs(bs.output_distribution(U3, [0, 1, 2], S3.T) - want).max()
check("5. complex S, m = n = 3, against first-quantised state vectors (1e-10)", err < 1e-10,
      f"{err:.1e}, sum {want.sum():.12f}")
check("5. the same comparison fails with S transposed", swapped > 1e-4, f"{swapped:.1e}")

# ------------------------------------------------------------------ 6. tritter
# Three identical photons on a balanced tritter [DR], suppression law: Campos, Phys. Rev. A 62, 013809 (2000);
# Tichy et al., Phys. Rev. Lett. 104, 220405 (2010).
F = np.exp(2j * np.pi * np.outer(range(3), range(3)) / 3) / np.sqrt(3)
P = dict(zip(map(tuple, bs.patterns(3, 3).tolist()), bs.output_distribution(F, [0, 1, 2], 1.0)))
two_one = [p for s, p in P.items() if len(set(s)) == 2]
check("6. tritter: P(1,1,1) = 1/3, all six (2,1,0) patterns zero",
      abs(P[(0, 1, 2)] - 1 / 3) < 1e-12 and len(two_one) == 6 and max(map(abs, two_one)) < 1e-12,
      f"P111 {P[(0, 1, 2)]:.6f}, max (2,1,0) {max(map(abs, two_one)):.1e}")

# ------------------------------------------------------------------ 7. loss
a, b = 0.7, 0.8
D = bs.lossy_distribution(U8, [0, 2, 5], 0.9, a, b)
worst = max(abs(sum(p for s, p in D.items() if len(s) == k) - comb(3, k) * (a * b) ** k * (1 - a * b) ** (3 - k))
            for k in range(4))
check("7. uniform loss gives binomial photon-number weights (eta_in eta_out)", worst < 1e-10, f"{worst:.1e}")

# direct calculation: modes 0..2 the chip, 3..5 input loss, 6..8 output loss
U3, S2 = bs.haar_unitary(3, rng), gram(2, rng)
ea, eb, inp = (0.9, 0.55, 0.7), (0.35, 0.8, 0.95), [0, 2]
big = np.eye(9, dtype=complex)
big[:3, :3] = U3
for c in range(3):
    big = mixer(9, c, 6 + c, eb[c]) @ big @ mixer(9, c, 3 + c, ea[c])
direct = {}
for s, p in zip(bs.patterns(9, 2).tolist(), bs.output_distribution(big, inp, S2)):
    key = tuple(c for c in s if c < 3)
    direct[key] = direct.get(key, 0.0) + p
for name, D, ref in (("unequal eta_in and eta_out", bs.lossy_distribution(U3, inp, S2, ea, eb), direct),):
    worst = max(abs(D.get(k, 0.0) - ref.get(k, 0.0)) for k in set(D) | set(ref))
    check(f"7. {name}, m = 3, n = 2, equals extra loss channels (1e-10)", worst < 1e-10, f"{worst:.1e}")

# ------------------------------------------------------------------ 8. Clements mesh
worst, counts = 0.0, True
for m in range(2, 13):
    th, ph = bs.clements_random(m, rng)
    U = bs.clements_unitary(th, ph, m)
    worst = max(worst, np.abs(U.conj().T @ U - np.eye(m)).max())
    counts = counts and len(th) == len(ph) == m * (m - 1) // 2 == len(bs._crossings(m)) \
        and raises(lambda: bs.clements_unitary(th[:-1], ph[:-1], m))
check("8. Clements mesh unitary (1e-12) with m(m-1)/2 crossings, m = 2..12", worst < 1e-12 and counts, f"{worst:.1e}")

# ------------------------------------------------------------------ 9. collisions
free = np.array([len(set(s)) == 4 for s in bs.patterns(8, 4).tolist()])
mean = np.mean([bs.output_distribution(bs.haar_unitary(8, rng), [0, 1, 2, 3], 1.0)[free].sum() for _ in range(200)])
check("9. no-collision fraction, 200 Haar meshes, m = 8, n = 4, within 5 % of 70/330",
      abs(mean / (70 / 330) - 1) < 0.05, f"{mean:.4f} vs {70 / 330:.4f}")

# ------------------------------------------------------------------ 10. rates
src = bs.Source(photons=0.55, overlap=0.96, g2=0.01, clock_Hz=800e6)          # [A] inputs of the rate check
chip = bs.Chip(channels=8, transmission=0.888, detector=0.82, dark_per_gate=1e-7, number_resolving=True)   # [A]
r = {f: bs.run_rates(src, chip, 4, f, extra_transmission=0.95) for f in ("passive", "switched", "sources")}
pt = 0.55 * 0.888 * 0.82 * 0.95
check("10. passive rate within 1 % of 6.55e4 /s; switched and sources closed forms",
      abs(r["passive"] / 6.55e4 - 1) < 0.01 and abs(r["switched"] / (800e6 / 4 * pt ** 4) - 1) < 1e-12
      and abs(r["sources"] / (800e6 * pt ** 4) - 1) < 1e-12, f"{r['passive']:.4g} /s")
onoff = bs.Chip(8, 0.888, 0.82, 1e-7, False)
rate, haar = bs.run_rates(src, onoff, 4, "passive", 0.95)
_, own = bs.run_rates(src, onoff, 4, "passive", 0.95, distribution=bs.output_distribution(U8, [0, 1, 2, 3], 0.96))
frac = bs.output_distribution(U8, [0, 1, 2, 3], 0.96)[free].sum()
check("10. on/off detectors: distinct-channel rate from the Haar average or the distribution given",
      abs(haar / rate - 70 / 330) < 1e-12 and abs(own / rate - frac) < 1e-10)

# ------------------------------------------------------------------ 11. bad input
notpsd = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
check("11. ValueError: overlap 1.2, S not positive, repeated inputs, n > 6",
      raises(lambda: bs.output_distribution(U8, [0, 1], 1.2))
      and raises(lambda: bs.output_distribution(U8, [0, 1, 2], notpsd))
      and raises(lambda: bs.output_distribution(U8, [0, 0], 1.0))
      and raises(lambda: bs.output_distribution(U8, list(range(7)), 1.0))
      and raises(lambda: bs.lossy_distribution(U8, [0, 1], 1.0, 1.1, 0.5)))

# ------------------------------------------------------------------ helpers of the interface
clicks = bs.click_patterns({(0, 0): 0.25, (0,): 0.25, (0, 1): 0.5}, 2)
p, q = np.array([0.8, 0.2]), np.array([0.2, 0.8])
c = bs.compare(p, q)
mean = 0.6 * np.log(4)
var = np.log(4) ** 2 - mean ** 2
check("12. click_patterns, compare and runs_5sigma on hand-worked cases",
      clicks == {frozenset({0}): 0.5, frozenset({0, 1}): 0.5} and abs(c["tv"] - 0.6) < 1e-12
      and abs(c["chernoff"] + np.log(0.8)) < 1e-12 and abs(bs.runs_5sigma(p, p, q) / (25 * var / mean ** 2) - 1) < 1e-12
      and raises(lambda: bs.runs_5sigma(p, q, p)))

print(f"\n{_N[1]}/{_N[0]} boson sampler checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
