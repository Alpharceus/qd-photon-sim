"""Checks of fsim_core/boson_sampler.py (M-channel chip fed by N imperfect single photons).

Each check compares with a closed form or with a calculation built here. Exit 0 iff every check passes.

Run:  python verify/verify_boson_sampler.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from itertools import permutations, product
from math import ceil, comb, factorial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402
import yaml                                                    # noqa: E402

from fsim_core import boson_sampler as bs                      # noqa: E402
from fsim_core.compose import engine, ensure_loaded            # noqa: E402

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

# ------------------------------------------------------------------ 13. on/off detectors without imperfections
clean = bs.Source(0.55, 0.96, 0.0, 800e6)
ideal = bs.Chip(8, 0.597, 0.90, 0.0, False)                                  # [A] inputs of the rate checks
worst = max(abs(bs.click_run(clean, ideal, n, f, 0.943, clock_fraction=1.0)["rate"]
                / bs.run_rates(clean, ideal, n, f, 0.943)[1] - 1)
            for n in range(1, 7) for f in ("passive", "switched", "sources"))
check("13. no dead time, dark, afterpulse or g2: click_run equals run_rates' distinct rate (1e-12)", worst < 1e-12,
      f"{worst:.1e}")

# ------------------------------------------------------------------ 14, 15. rates with dead time
EXTRA = {2: 0.965, 3: 0.943, 4: 0.943, 5: 0.922, 6: 0.922}                    # [A]
for label, eta, tau, want in (("14. detector 0.90, dead time 42 ns", 0.90, 42e-9, (2.69e6, 3.85e4, 367, 1.98, 6.81e-3)),
                              ("15. detector 0.25, dead time 3 ns", 0.25, 3e-9,
                               (9.32e5, 5.99e3, 21.7, 0.0402, 4.60e-5))):
    chip_d = bs.Chip(8, 0.597, eta, 0.0, False, dead_time_s=tau)
    got = [bs.click_run(clean, chip_d, n, "passive", EXTRA[n])["rate"] for n in range(2, 7)]
    worst = max(abs(g / w - 1) for g, w in zip(got, want))
    check(f"{label}, passive, n = 2..6: rates within 1 %", worst < 0.01,
          " ".join(f"{g:.3g}" for g in got) + f"; worst {worst:.2%}")
frac = bs.click_run(clean, bs.Chip(8, 0.597, 0.90, 0.0, False, dead_time_s=42e-9), 4, "passive", 0.943)["clock_fraction"]
check("14. best clock fraction for n = 4 is 0.29 (0.01)", abs(frac - 0.29) <= 0.01, f"{frac:.4f}")

# ------------------------------------------------------------------ 16. dead time, click by click
q, gap = 0.55 * 0.597 * 0.9 * 0.943 / 3, ceil(42e-9 * 800e6 - 1e-9)          # a detector is ready again gap gates later
live = bs.click_run(clean, bs.Chip(8, 0.597, 0.90, 0.0, False, dead_time_s=42e-9), 3, "passive", 0.943, 1.0)["live"]
sim = np.random.default_rng(42)
ready, batches, size = [0] * 8, [], 1_000_000
for b in range(20):
    hit = sim.random((size, 3)) < q                                          # photon of port i detected in this gate
    gates = np.flatnonzero(hit.any(axis=1))
    where = np.where(hit[gates], sim.integers(0, 8, (len(gates), 3)), -1)
    all_runs = seen = 0
    for g, ds in zip((gates + b * size).tolist(), where.tolist()):
        clicked = {d for d in ds if d >= 0}
        whole = len(clicked) == 3
        all_runs += whole
        fired = 0
        for d in clicked:
            if g >= ready[d]:
                ready[d] = g + gap
                fired += 1
        seen += whole and fired == 3
    batches.append((seen, all_runs))
seen, all_runs = np.array(batches, float).T
loss = seen.sum() / all_runs.sum()
sd = np.std(seen / all_runs, ddof=1) / np.sqrt(len(batches))
check("16. n = 3, 42 ns: simulated loss factor equals live^3 within 4 sd or 5 %",
      abs(loss - live ** 3) <= max(4 * sd, 0.05 * live ** 3),
      f"sim {loss:.4f} +- {sd:.4f}, live^3 {live ** 3:.4f}, {int(all_runs.sum())} runs before dead time")

# ------------------------------------------------------------------ 17. two photons from the source
base = bs.Chip(8, 0.597, 0.90, 0.0, False)
w = {g: bs.click_run(bs.Source(0.55, 0.96, g, 800e6), base, 4, "passive", 0.943)["wrong_g2"]
     for g in (0.02, 2e-4, 1e-4)}
check("17. wrong_g2, n = 4 passive, g2 = 0.02, is 0.11 (0.01) and linear at small g2",
      abs(w[0.02] - 0.11) <= 0.01 and abs(w[2e-4] / w[1e-4] - 2) < 1e-3, f"{w[0.02]:.4f}, ratio {w[2e-4] / w[1e-4]:.5f}")

# ------------------------------------------------------------------ 18. dark counts and afterpulses
spad = bs.Chip(8, 0.597, 0.25, 1.25e-6, False, dead_time_s=3e-9, afterpulse=0.005)
got = [bs.click_run(bs.Source(0.55, 0.98, 0.001, 800e6), spad, n, "passive", EXTRA[n])["false_counts"]
       for n in (2, 3, 4)]
check("18. false_counts, passive, n = 2, 3, 4: 0.022, 0.056, 0.11 within 10 %",
      max(abs(g / x - 1) for g, x in zip(got, (0.022, 0.056, 0.11))) < 0.1, " ".join(f"{g:.4f}" for g in got))
noisy_src = bs.Source(0.55, 0.96, 0.001, 800e6)
a, b = (bs.click_run(noisy_src, spad, 4, f, 0.943)["false_counts"] for f in ("switched", "sources"))
da, db = (1.25e-6 + 0.005 * -np.expm1(-4 * 0.55 * 0.597 * 0.25 * 0.943 / 8) / k for k in (4, 1))
check("18. switched counts afterpulses in one gate in n only", abs(a / b / (da / db) - 1) < 1e-2, f"{a / b:.4f}")

# ------------------------------------------------------------------ 19. noisy distribution
idx = [0, 1, 2]
keep = np.array([len(set(s)) == 3 for s in bs.patterns(8, 3).tolist()])
good, bad = (bs.output_distribution(U8, idx, M)[keep] for M in (0.96, 0.0))
good, bad = good / good.sum(), bad / bad.sum()
mix = bs.noisy_distribution(U8, idx, 0.96, 0.1, 0.2)
check("19. noisy_distribution sums to 1; limits true, distinguishable and uniform; bad shares raise",
      len(mix) == comb(8, 3) and abs(mix.sum() - 1) < 1e-12
      and np.abs(mix - (0.7 * good + 0.1 * bad + 0.2 / 56)).max() < 1e-12
      and np.abs(bs.noisy_distribution(U8, idx, 0.96, 0, 0) - good).max() < 1e-12
      and np.abs(bs.noisy_distribution(U8, idx, 0.96, 1, 0) - bad).max() < 1e-12
      and np.abs(bs.noisy_distribution(U8, idx, 0.96, 0, 1) - 1 / 56).max() < 1e-12
      and raises(lambda: bs.noisy_distribution(U8, idx, 0.96, 0.6, 0.6)))

# ------------------------------------------------------------------ 20. source from the composed engine
ensure_loaded()
card = yaml.safe_load((ROOT / "cards" / "composed" / "example-electrical-q200k-inas.yaml").read_text(encoding="utf-8"))
composed = card["design"]["composed"]
sc = engine.evaluate_spec(composed)["scalars"]
eta = composed["structure"]["params"]["eta_out"]["value"]
s = bs.source_from_scalars(sc, 800e6, eta_out=eta)
check("20. source_from_scalars on example-electrical-q200k-inas: photons 0.45 to 0.55",
      0.45 <= s.photons <= 0.55 and s.overlap == sc["onehole"]["overlap"] and s.g2 == sc["g2_0"] and s.clock_Hz == 800e6,
      f"photons {s.photons:.4f}, overlap {s.overlap:.4f}, g2 {s.g2:.2e}, eta_out {eta}")

print(f"\n{_N[1]}/{_N[0]} boson sampler checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
