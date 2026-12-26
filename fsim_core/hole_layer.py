"""A thin hole layer next to the optical dot: refill of the s-hole vacancy, and the cycle with all hole states.

fsim_core.oneway_source assumes a refill time. This module computes it: a dot that holds six holes (shells s, p, d as
six in-plane orbitals), a thin two-dimensional hole gas a few nm away, exact many-hole states, and the photon cycle
with all thermally populated states. It also gives what the layer does to the electron count: screened pair energies
and extra noise in the hop line shape.

Part A, states. Oscillator orbitals of length l, shells 0, gap, 2 gap (d and 2s shifted for a harder wall), one heavy
hole band, in-plane motion only [A]. Exact diagonalisation of N holes, with or without the s electron (its cloud is
the hole s orbital [A]). Coulomb integrals, C = 1439.96 / eps_r meV nm, F from cos^2 vertical profiles:

    V_ab,cd = int d2q/(2 pi)^2 (2 pi C / q) F(q) rho_ab(q) rho_cd(-q)

Part B, jumps between states. Acoustic phonons (LA and two TA, deformation potential and piezo, up to 30 meV), with
q = E / (hbar c) and n the Bose number:

    rate = sum_modes q / (8 pi^2 hbar rho c^2) int dOmega (Xi^2 q^2 + P^2) f_z^2 |sum D_ab rho_ab|^2 (n + 1)

and Coulomb scattering with the layer:

    rate = (2 / hbar) int q dq/(2 pi) (2 pi C F / q)^2 <|sum D_ab rho_ab|^2> (-Im chi(q, E)) (1 + n)

Upward rates follow by detailed balance.

Part C, layer response: 2D Lindhard function at finite temperature, spin 2, Mermin collision broadening, RPA.

Part D, photons: (six holes and electron, no photon) <-> (five holes, one photon in the closed cavity), per spin
sector, with pair rates k = g^2 / 2 |A_fi|^2 R(E_i - E_f - hbar w_c), R from oneway_source.hop_rates with
phonon_factor 1 and extra_width_meV 0.1.

Part E, electrons: screened pair energies (static response) and the layer noise in a hop,

    J(E) = (1 / (pi hbar)) int q dq/(2 pi) (2 pi C / q)^2 [rho_B F_B - rho_A F_A]^2 (-Im chi(q, E))

Units: meV, nm, ps, K; densities in cm^-2; couplings g, kappa, leak and linewidths in ueV.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import eval_genlaguerre, j0, j1

from fsim_core import oneway_source as osm
from fsim_core import swept_cavity as sc

HBAR = osm.HBAR_MEV                     # meV ps
KB = osm.KB_MEV                         # meV / K
_HB2_2M0 = osm._HB2_2M0                 # meV nm^2
_COULOMB = osm._COULOMB                 # meV nm
_JM3 = 6.2415e-6                        # J/m^3 -> meV/nm^3
_ORB = [(n, k - n) for k in range(3) for n in range(k, -1, -1)]      # (nx, ny) of the shells s, p, d
_NORB = len(_ORB)
_SHELL = np.array([a + b for a, b in _ORB])

# density kg/m^3, sound speeds nm/ps, a_v and b eV, e14 C/m^2, eps_r [E: handbook class values]
MATERIALS = {"InP": dict(rho=4810.0, cl=4.6, ct=3.1, av=0.6, b=-2.0, e14=0.035, eps=12.5),
             "GaAs": dict(rho=5317.0, cl=5.11, ct=3.34, av=1.16, b=-2.0, e14=0.16, eps=12.9),
             "InGaAs": dict(rho=5500.0, cl=4.5, ct=3.0, av=1.0, b=-1.9, e14=0.1, eps=13.5)}

LEVEL_ORDERS = {"equal": (0.0, 0.0), "intermediate": (0.15, 0.40), "hard_wall": (0.31, 0.77)}   # d, 2s / gap [A]

_PHONON_MAX = 30.0                      # meV, highest phonon energy [A]
_EGRID = np.concatenate([np.geomspace(0.03, _PHONON_MAX, 46), np.arange(32.0, 131.0, 3.0)])     # [A: numerical]
_x, _w = np.polynomial.legendre.leggauss(60)
_Q, _WQ = (_x + 1.0) / 2.0 * 1.2, _w / 2.0 * 1.2        # wave numbers of the layer scattering, 1/nm [A: numerical]
_NPHI = 16
_PHI = (np.arange(_NPHI) + 0.5) * 2.0 * np.pi / _NPHI
_x, _w = np.polynomial.legendre.leggauss(400)
_U, _WU = (_x + 1.0) / 2.0, _w / 2.0                    # nodes on 0..1 of the static response [A: numerical]
_CAVITY_DETUNINGS = (0.0, -1.0)         # meV from the line, tried by layer_source [A]
_OPENING = 0.955                        # leaving / stored, exact runs with a 50 ps opening to 83 ueV, 1 ueV loss [DR]
_E_HOP = np.concatenate([[0.1, 0.3, 0.6], np.arange(1.0, 100.0, 1.0)])          # meV, grid of hop_noise
_HOLE_L = 1.06                          # lateral width of the hole cloud over the electron's, screening [A]


# ------------------------------------------------------------------ orbitals and Coulomb integrals

def _t1(n, m, x):
    """<n| exp(i q x) |m> of a 1D oscillator with |0> ~ exp(-x^2 / 2 l^2), x = q l / sqrt 2."""
    a, b = max(n, m), min(n, m)
    return (np.exp(-x * x / 2.0) * math.sqrt(math.factorial(b) / math.factorial(a)) * (1j * x) ** (a - b)
            * eval_genlaguerre(b, a - b, x * x))


def _form_factors(l_nm, qx, qy):
    """rho_ab(q) of the orbital pair densities, shape (6, 6) + qx.shape."""
    x, y = qx * l_nm / np.sqrt(2.0), qy * l_nm / np.sqrt(2.0)
    X = [[_t1(a, b, x) for b in range(3)] for a in range(3)]
    Y = [[_t1(a, b, y) for b in range(3)] for a in range(3)]
    return np.array([[X[a[0]][b[0]] * Y[a[1]][b[1]] for b in _ORB] for a in _ORB])


def _fzz(q, h1, h2, d, n=60):
    """F(q) = <exp(-q |z1 - z2 + d|)> over cos^2 profiles of widths h1 and h2, centres d apart."""
    z = (np.arange(n) + 0.5) / n - 0.5
    p = np.cos(np.pi * z) ** 2
    p /= p.sum()
    D = np.abs(z[:, None] * h1 - z[None] * h2 + d).ravel()
    P = (p[:, None] * p[None]).ravel()
    q = np.atleast_1d(q)
    return np.concatenate([np.exp(-np.outer(part, D)) @ P for part in np.array_split(q, q.size // 64 + 1)])


def _fz1(qz, h):
    """Form factor of the density (2 / h) cos^2(pi z / h)."""
    u = qz * h
    d = u * (4.0 * np.pi**2 - u * u)
    big = np.abs(d) > 1e-9
    return np.where(big, 8.0 * np.pi**2 * np.sin(u / 2.0) / np.where(big, d, 1.0), 1.0)


@lru_cache(maxsize=16)
def _coulomb(l_nm, height_nm, eps_r, norb=_NORB):
    """(V_ab,cd, attraction A_ab to the s electron) on the first norb orbitals [meV]."""
    x, w = np.polynomial.legendre.leggauss(48)
    q = (x + 1.0) / 2.0 * 7.0 / l_nm
    wq = w / 2.0 * 7.0 / l_nm
    nf = 24
    f = np.arange(nf) * 2.0 * np.pi / nf
    Q, F = np.meshgrid(q, f, indexing="ij")
    rho = _form_factors(l_nm, (Q * np.cos(F)).ravel(), (Q * np.sin(F)).ravel())[:norb, :norb].reshape(norb**2, -1)
    # d2q/(2 pi)^2 * 2 pi C / q = dq dphi C / (2 pi); rho_cd(-q) = conj(rho_cd(q)) for real orbitals
    g = np.repeat(wq * _fzz(q, height_nm, height_nm, 0.0, n=80), nf) * (2.0 * np.pi / nf) * _COULOMB / eps_r
    g = g / (2.0 * np.pi)
    V = ((rho * g) @ rho.conj().T).real.reshape((norb,) * 4)
    A = ((rho * g) @ np.exp(-Q.ravel() ** 2 * l_nm**2 / 4.0)).real.reshape(norb, norb)
    return V, A


def _strings(n, k):
    return [sum(1 << i for i in c) for c in itertools.combinations(range(n), k)]


def _sign(s, b):
    return -1.0 if bin(s & ((1 << b) - 1)).count("1") % 2 else 1.0


@lru_cache(maxsize=None)
def _emat(k):
    """<i| a+_a a_b |j> for k equal fermions in 6 orbitals, shape (6, 6, dim, dim)."""
    st = _strings(_NORB, k)
    ix = {s: i for i, s in enumerate(st)}
    E = np.zeros((_NORB, _NORB, len(st), len(st)))
    for j, s in enumerate(st):
        for b in range(_NORB):
            if s >> b & 1:
                t = s ^ (1 << b)
                for a in range(_NORB):
                    if not t >> a & 1:
                        E[a, b, ix[t | 1 << a], j] = _sign(s, b) * _sign(t, a)
    return E


@lru_cache(maxsize=None)
def _annihilate_s(k):
    """a_s: k equal fermions -> k - 1."""
    st = _strings(_NORB, k)
    ix = {s: i for i, s in enumerate(_strings(_NORB, k - 1))}
    A = np.zeros((len(ix), len(st)))
    for j, s in enumerate(st):
        if s & 1:
            A[ix[s ^ 1], j] = 1.0
    return A


class HoleStates:
    """N holes (n_up of one spin) in the dot, with or without the s electron. Built by hole_states.

    length_nm is the oscillator length, t the one-body matrix, V the Coulomb integrals, A the attraction of the
    electron. Energies and vectors of each sector are cached.
    """

    def __init__(self, U_ss_meV, gap_meV, height_nm, d_shift, s2_shift, eps_r, length_nm):
        self.U_ss_meV, self.gap_meV, self.height_nm = U_ss_meV, gap_meV, height_nm
        self.d_shift, self.s2_shift, self.eps_r, self.length_nm = d_shift, s2_shift, eps_r, length_nm
        self.V, self.A = _coulomb(length_nm, height_nm, eps_r)
        t = np.diag(gap_meV * _SHELL.astype(float))
        dd, ds = d_shift * gap_meV, s2_shift * gap_meV
        i, j, k = _ORB.index((2, 0)), _ORB.index((1, 1)), _ORB.index((0, 2))
        t[i, i] += (dd + ds) / 2.0
        t[k, k] += (dd + ds) / 2.0
        t[i, k] += (ds - dd) / 2.0
        t[k, i] += (ds - dd) / 2.0
        t[j, j] += dd
        self.t = t
        self._cache = {}

    def _sectors(self, N):
        return range(max(0, N - _NORB), min(_NORB, N) + 1)

    def sector(self, N, n_up, electron):
        """(energies, eigenvectors) of n_up spin-up and N - n_up spin-down holes, in meV; electron adds -A."""
        key = (N, n_up, bool(electron))
        if key not in self._cache:
            if n_up not in self._sectors(N):
                raise ValueError(f"n_up must be in {self._sectors(N)} for N = {N}, got {n_up}")
            t = self.t - (self.A if electron else 0.0)
            V = self.V
            Eu, Ed = _emat(n_up), _emat(N - n_up)
            du, dd = Eu.shape[-1], Ed.shape[-1]

            def same(E):
                H = np.einsum("ab,abij->ij", t - 0.5 * np.einsum("abbd->ad", V), E)
                W = np.einsum("abcd,cdij->abij", V, E, optimize=True)
                return H + 0.5 * np.einsum("abik,abkj->ij", E, W, optimize=True)

            H = np.kron(same(Eu), np.eye(dd)) + np.kron(np.eye(du), same(Ed))
            W = np.einsum("abcd,cdkl->abkl", V, Ed, optimize=True)
            H = H.reshape(du, dd, du, dd) + np.einsum("abij,abkl->ikjl", Eu, W, optimize=True)
            self._cache[key] = np.linalg.eigh(H.reshape(du * dd, du * dd))
        return self._cache[key]

    def _ground(self, N, electron):
        """Lowest energy of N holes (the sectors with the smallest |S_z| contain every multiplet)."""
        return self.sector(N, (N + 1) // 2, electron)[0][0]

    def lines(self, N=6, weight_min=0.05):
        """[(photon energy, weight, final energy above ground)] from the ground state of N holes and the electron,
        strongest first. The photon energy is relative to E0(N, e) - E0(N - 1), so it equals minus the final energy.
        Degenerate final states are summed; the weight is |<f| a_s |i>|^2 of the spin-up hole that recombines."""
        nu = (N + 1) // 2
        ei, vi = self.sector(N, nu, True)
        ef, vf = self.sector(N - 1, nu - 1, False)
        amp = _amplitudes(vf, nu, N - nu, vi[:, :1])[:, 0]
        f0 = self._ground(N - 1, False)
        out = []
        start = 0
        for k in range(1, ef.size + 1):
            if k == ef.size or ef[k] - ef[start] > 1e-6:
                w = float(np.sum(amp[start:k] ** 2))
                if w > weight_min:
                    above = float(ef[start] - f0)
                    out.append((float(ei[0] - ef[start] - (self._ground(N, True) - f0)), w, above))
                start = k
        return sorted(out, key=lambda x: -x[1])

    def partition(self, N, T_K, electron):
        """Sum of exp(-(E - E0) / k_B T) over all states of N holes."""
        sc._positive("T_K", T_K)
        e0 = self._ground(N, electron)
        return float(sum(np.exp(-(self.sector(N, n, electron)[0] - e0) / (KB * T_K)).sum() for n in self._sectors(N)))


def _amplitudes(vf, n_up, n_down, vi):
    """<f| a_s,up |i> for the columns of vf and vi."""
    A = _annihilate_s(n_up)
    d2, d3 = A.shape
    dd = vi.shape[0] // d3
    out = A @ vi.reshape(d3, -1)
    return vf.T @ out.reshape(d2 * dd, -1)


@lru_cache(maxsize=16)
def hole_states(U_ss_meV, gap_meV, height_nm, d_shift=0.0, s2_shift=0.0, eps_r=12.5) -> HoleStates:
    """HoleStates whose length gives the s-s Coulomb energy U_ss. d_shift and s2_shift are in units of gap."""
    for name, v in (("U_ss_meV", U_ss_meV), ("gap_meV", gap_meV), ("height_nm", height_nm), ("eps_r", eps_r)):
        sc._positive(name, v)
    sc._finite("d_shift", d_shift)
    sc._finite("s2_shift", s2_shift)

    def excess(l):
        return _coulomb.__wrapped__(l, height_nm, eps_r, 1)[0][0, 0, 0, 0] - U_ss_meV

    if excess(1.0) * excess(60.0) > 0:
        raise ValueError(f"U_ss_meV = {U_ss_meV} gives no length from 1 to 60 nm")
    return HoleStates(U_ss_meV, gap_meV, height_nm, d_shift, s2_shift, eps_r, float(brentq(excess, 1.0, 60.0)))


# ------------------------------------------------------------------ Part C: layer response

@dataclass(frozen=True)
class HoleLayer:
    """A thin hole gas parallel to the dot."""
    density_cm2: float              # 1e10 .. 1e13
    distance_nm: float = 8.5        # centre of the dot to centre of the layer
    width_nm: float = 4.0
    mass: float = 0.15              # in-plane hole mass [A]
    collision_meV: float = 8.0      # hbar / scattering time [A]: about 1000 cm2/Vs
    eps_r: float = 12.5             # [A]


def _check_layer(layer, height_nm=None):
    if not isinstance(layer, HoleLayer):
        raise ValueError(f"layer must be a HoleLayer, got {type(layer).__name__}")
    _check_density("density_cm2", layer.density_cm2)
    sc._nonneg("distance_nm", layer.distance_nm)
    sc._positive("width_nm", layer.width_nm)
    sc._positive("mass", layer.mass)
    sc._nonneg("collision_meV", layer.collision_meV)
    sc._positive("eps_r", layer.eps_r)
    if height_nm is not None:
        sc._positive("height_nm", height_nm)
        if layer.distance_nm < 0.5 * (height_nm + layer.width_nm):
            raise ValueError(f"distance_nm = {layer.distance_nm} puts the layer inside the dot: at least "
                             f"{0.5 * (height_nm + layer.width_nm)} nm")


def _check_density(name, value):
    sc._positive(name, value)
    if not 1e10 <= value <= 1e13:
        raise ValueError(f"{name} must be from 1e10 to 1e13 cm^-2, got {value:.3g}")


def _fermi_level(n_nm2, mass, T_K):
    """Chemical potential (meV from the band edge) of a 2D gas with spin 2."""
    x = n_nm2 / (mass / (np.pi * 2.0 * _HB2_2M0) * KB * T_K)
    return float(KB * T_K * (x + np.log(-np.expm1(-x))))


class LayerResponse:
    """Density response of the layer at one temperature [1/(meV nm^2)]; built by response."""

    def __init__(self, layer, T_K, density_cm2):
        self.layer, self.T_K, self.density_cm2 = layer, T_K, density_cm2
        kT = KB * T_K
        self._h2m = _HB2_2M0 / layer.mass
        self.mu_meV = _fermi_level(density_cm2 * 1e-14, layer.mass, T_K)
        # occupation of the kx strip, integrated over ky (g(-kx) = g(kx))
        kx = np.linspace(-3.0, 3.0, 6001)
        y = np.linspace(0.0, 3.5, 1500)
        half = np.concatenate([
            (1.0 / (1.0 + np.exp(np.clip((self._h2m * (part[:, None] ** 2 + y**2) - self.mu_meV) / kT, -60, 700))))
            .sum(1) for part in np.array_split(kx[3000:], 20)]) * (y[1] - y[0]) * 2.0 / (2.0 * np.pi)
        self._kx = kx
        self._g = np.concatenate([half[:0:-1], half])

    def chi0(self, q, z):
        """Lindhard function of the free layer, spin 2, at complex energy z (meV); z = 0 is the static value.

        Off z = 0 it is a sum on a grid: an imaginary part far below hbar^2 q dk / m (about 0.5 q meV) gives noise."""
        qs = np.atleast_1d(np.asarray(q, dtype=float))
        if z == 0:
            out = self._static0(qs)
        else:
            a = self._h2m * (qs[:, None] ** 2 + 2.0 * qs[:, None] * self._kx)
            out = 2.0 * ((1.0 / (z - a) - 1.0 / (z + a)) @ self._g) * (self._kx[1] - self._kx[0]) / (2.0 * np.pi)
        return out[0] if np.ndim(q) == 0 else out

    def _static0(self, qs):
        """Static Lindhard at finite T as the thermal average of the T = 0 function (Maldague)."""
        kT = KB * self.T_K
        mu_c = self._h2m * qs**2 / 4.0                  # Fermi level at which 2 k_F = q
        fermi = 0.5 * (1.0 + np.tanh((self.mu_meV - mu_c) / (2.0 * kT)))
        e = mu_c[:, None] * (1.0 - _U**2)               # mu' = mu_c (1 - u^2)
        weight = 1.0 / (4.0 * kT * np.cosh(np.clip((self.mu_meV - e) / (2.0 * kT), -300, 300)) ** 2)
        below = mu_c * (weight @ (_WU * (1.0 - _U) * 2.0 * _U))
        return -self.layer.mass / (np.pi * 2.0 * _HB2_2M0) * (fermi + below)

    def _screen(self, qs, chi):
        F = _fzz(qs, self.layer.width_nm, self.layer.width_nm, 0.0)
        return chi / (1.0 - 2.0 * np.pi * _COULOMB / self.layer.eps_r / qs * F * chi)

    def loss(self, q_array, E_meV):
        """-Im chi of the interacting layer (Mermin, RPA) at energy E_meV > 0."""
        sc._positive("E_meV", E_meV)
        qs = np.atleast_1d(np.asarray(q_array, dtype=float))
        gam = self.layer.collision_meV
        if gam <= 0:
            chi = self.chi0(qs, E_meV + 0.05j)
        else:
            c = self.chi0(qs, E_meV + 1j * gam)
            st = self._static0(qs)
            chi = (1.0 + 1j * gam / E_meV) * c / (1.0 + 1j * gam / E_meV * c / st)
        return np.maximum(-self._screen(qs, chi).imag, 0.0)    # the grid sum leaves -1e-7 where the loss is zero

    def static(self, q_array):
        """Static chi of the interacting layer (negative)."""
        qs = np.atleast_1d(np.asarray(q_array, dtype=float))
        return self._screen(qs, self._static0(qs))


@lru_cache(maxsize=8)
def _response(layer, T_K, density_cm2):
    return LayerResponse(layer, T_K, density_cm2)


def response(layer, T_K, density_cm2=None) -> LayerResponse:
    """LayerResponse at T_K; density_cm2 replaces the layer's density (for example the one felt under the dot)."""
    _check_layer(layer)
    sc._positive("T_K", T_K)
    n = layer.density_cm2 if density_cm2 is None else density_cm2
    sc._positive("density_cm2", n)
    return _response(layer, float(T_K), float(n))


# ------------------------------------------------------------------ Part B: jumps

@lru_cache(maxsize=4)
def _phonon_tensor(length_nm, height_nm, material, T_K):
    """S_e (36 x 36) with downward one-phonon rate = D^T S_e D, on the energies of _EGRID up to _PHONON_MAX."""
    m = MATERIALS[material]
    x, w = np.polynomial.legendre.leggauss(24)
    nf = 12
    f = (np.arange(nf) + 0.5) * 2.0 * np.pi / nf
    C, F = (a.ravel() for a in np.meshgrid(x, f, indexing="ij"))
    W = np.repeat(w, nf) * 2.0 * np.pi / nf
    S = np.sqrt(1.0 - C * C)
    n = np.array([S * np.cos(F), S * np.sin(F), C])
    e1 = np.array([C * np.cos(F), C * np.sin(F), -S])
    e2 = np.array([-np.sin(F), np.cos(F), 0.0 * F])
    pz = 2.0 * m["e14"] / (m["eps"] * 8.8541878e-12) * 1e3 * 1e-9          # meV / nm
    modes = []
    for e, c in ((n, m["cl"]), (e1, m["ct"]), (e2, m["ct"])):     # a_v > 0: E_hh = a_v Tr + b/2 (xx + yy - 2 zz)
        tr = (e * n).sum(0)
        Xi = 1e3 * (m["av"] * tr + m["b"] / 2.0 * (tr - 3.0 * e[2] * n[2]))
        P = pz * (e[0] * n[1] * n[2] + e[1] * n[0] * n[2] + e[2] * n[0] * n[1])
        modes.append((c, Xi, P))
    energies = _EGRID[_EGRID <= _PHONON_MAX * (1.0 + 1e-9)]
    out = np.zeros((energies.size, _NORB**2, _NORB**2))
    for k, e in enumerate(energies):
        for c, Xi, P in modes:
            q = e / HBAR / c
            rho = _form_factors(length_nm, q * n[0], q * n[1]).reshape(_NORB**2, -1)
            g = W * (Xi**2 * q * q + P**2) * _fz1(q * n[2], height_nm) ** 2
            pref = q / (8.0 * np.pi**2 * HBAR * m["rho"] * (c * 1e3) ** 2 * _JM3)
            out[k] += pref * ((rho * g) @ rho.conj().T).real
        out[k] /= -np.expm1(-e / (KB * T_K))
    return out


@lru_cache(maxsize=4)
def _layer_tensor(length_nm, height_nm, resp):
    """The same for Coulomb scattering with the layer, on all of _EGRID."""
    rho = _form_factors(length_nm, _Q[:, None] * np.cos(_PHI), _Q[:, None] * np.sin(_PHI)).reshape(_NORB**2, _Q.size, -1)
    RQ = np.einsum("aqf,bqf->qab", rho, rho.conj(), optimize=True).real / _NPHI
    layer = resp.layer
    pot = (2.0 * np.pi * _COULOMB / layer.eps_r / _Q * _fzz(_Q, height_nm, layer.width_nm, layer.distance_nm)) ** 2
    out = np.empty((_EGRID.size, _NORB**2, _NORB**2))
    for k, e in enumerate(_EGRID):
        coeff = 2.0 / HBAR * _Q * _WQ / (2.0 * np.pi) * pot * resp.loss(_Q, e) / -np.expm1(-e / (KB * resp.T_K))
        out[k] = np.tensordot(coeff, RQ, axes=1)
    out.setflags(write=False)
    return out


def _tensor(states, T_K, resp, material):
    """Total downward-rate tensor on _EGRID; material None means no phonons."""
    S = np.zeros((_EGRID.size, _NORB**2, _NORB**2))
    if material is not None:
        if material not in MATERIALS:
            raise ValueError(f"material must be one of {', '.join(MATERIALS)} or None, got {material!r}")
        ph = _phonon_tensor(states.length_nm, states.height_nm, material, T_K)
        S[:len(ph)] = ph
    if resp is not None:
        S += _layer_tensor(states.length_nm, states.height_nm, resp)
    return S


def _pair_rates(D, dE, S):
    """Downward rates for the transition densities D (36, M) and energies dE (M), linear in log energy."""
    e = np.clip(dE, _EGRID[0], _EGRID[-1])
    k = np.clip(np.searchsorted(_EGRID, e) - 1, 0, _EGRID.size - 2)
    a = (np.log(e) - np.log(_EGRID[k])) / (np.log(_EGRID[k + 1]) - np.log(_EGRID[k]))
    v = np.zeros(dE.size)
    for m in range(_EGRID.size):
        for kk, weight in ((k, 1.0 - a), (k + 1, a)):
            z = np.nonzero(kk == m)[0]
            for c in range(0, z.size, 20000):
                part = z[c:c + 20000]
                d = D[:, part]
                v[part] += weight[part] * np.einsum("an,an->n", d, S[m] @ d)
    return np.maximum(v, 0.0)                           # rounding of a positive quadratic form


def _densities(V, n_up, n_down):
    """D[a * 6 + b, k, m] = <k| sum over spins a+_a a_b |m> among the columns of V."""
    Eu, Ed = _emat(n_up), _emat(n_down)
    X = V.reshape(Eu.shape[-1], Ed.shape[-1], -1)
    N = X.shape[2]
    D = np.zeros((_NORB**2, N, N))
    flat = X.reshape(-1, N).T
    for a in range(_NORB):
        for b in range(_NORB):
            y = np.einsum("il,ljm->ijm", Eu[a, b], X, optimize=True)
            y += np.einsum("jl,ilm->ijm", Ed[a, b], X, optimize=True)
            D[a * _NORB + b] = flat @ y.reshape(-1, N)
    return D


def _jump_matrix(E, V, n_up, n_down, S, T_K):
    """G[i, f]: rate from state i to state f among the states E, V; detailed balance built in."""
    D = _densities(V, n_up, n_down)
    dE = E[:, None] - E[None]
    i, f = np.nonzero(dE > 1e-6)
    v = _pair_rates(D[:, f, i], dE[i, f], S)
    G = np.zeros((E.size, E.size))
    G[i, f] = v
    G[f, i] = v * np.exp(-dE[i, f] / (KB * T_K))
    return G


def jump_rates(states, N, n_up, electron, T_K, layer=None, material="InP"):
    """(energies, G) of one sector, G[i, f] the rate from state i to state f in 1/ps (all states of the sector).

    No geometry check: the layer may lie in the plane of the dot, as in published wetting-layer calculations.
    """
    sc._positive("T_K", T_K)
    resp = None if layer is None else response(layer, T_K)
    E, V = states.sector(N, n_up, electron)
    S = _tensor(states, float(T_K), resp, material)
    return E, _jump_matrix(E, V, n_up, N - n_up, S, T_K)


def _exit_times(states, T_K, S, lines):
    """(photon energy, weight, exit time of the final state in ps) for lines of six holes."""
    E, V = states.sector(5, 2, False)
    D = _densities(V, 2, 3)
    f0 = states._ground(5, False)
    out = []
    for photon, weight, above in lines:
        total = []
        for k in np.nonzero(np.abs(E - f0 - above) <= 1e-6)[0]:
            dE = E[k] - E
            down, up = np.nonzero(dE > 1e-6)[0], np.nonzero(dE < -1e-6)[0]
            rate = _pair_rates(D[:, down, k], dE[down], S).sum()
            rate += (_pair_rates(D[:, k, up], -dE[up], S) * np.exp(dE[up] / (KB * T_K))).sum()
            total.append(rate)
        rate = float(np.mean(total))                    # degenerate members have equal total rates
        out.append((photon, weight, 1.0 / rate if rate > 0 else float("inf")))
    return out


def exit_times(states, T_K, layer=None, material="InP") -> list:
    """[(photon energy, weight, exit time in ps)] for the lines of lines(6): how fast the final five-hole state is
    left by one phonon or one layer scattering, up or down."""
    sc._positive("T_K", T_K)
    if layer is not None:
        _check_layer(layer, states.height_nm)
    resp = None if layer is None else response(layer, T_K)
    return _exit_times(states, T_K, _tensor(states, float(T_K), resp, material), states.lines(6))


def level_spread(states, N, T_K):
    """(mean_meV, spread_meV) of the energy an electron costs when it is added suddenly to a thermal N-hole state.

    Weight p_i |<f|i>|^2, i without and f with the electron in the same spin sector; energies E_f - E_i relative to
    E0(N, e) - E0(N). Mean and standard deviation, states i with thermal weight below 1e-5 left out. Diagnostic only.
    """
    if N not in (5, 6, 7):
        raise ValueError(f"N must be 5, 6 or 7, got {N!r}")
    sc._positive("T_K", T_K)
    e0, e0_e = states._ground(N, False), states._ground(N, True)
    Z = states.partition(N, T_K, False)
    weights, values = [], []
    for nu in states._sectors(N):
        ei, vi = states.sector(N, nu, False)
        p = np.exp(-(ei - e0) / (KB * T_K)) / Z
        keep = np.nonzero(p >= 1e-5)[0]
        if not keep.size:
            continue
        ef, vf = states.sector(N, nu, True)
        weights.append((p[keep] * (vf.T @ vi[:, keep]) ** 2).ravel())
        values.append((ef[:, None] - ei[None, keep]).ravel() - (e0_e - e0))
    w, x = np.concatenate(weights), np.concatenate(values)
    mean = float(w @ x / w.sum())
    return mean, float(np.sqrt(w @ (x - mean) ** 2 / w.sum()))


# ------------------------------------------------------------------ Part D: the cycle with all hole states

def _cycle_matrix(G_i, G_f, amp2, gain, optical_rates, T_K, g_ueV, kappa_int_ueV, leak_ueV):
    """Generator on (initial states, final states with one photon). G[i, f] are the jumps from i to f, amp2[f, i]
    the optical weights, gain[f, i] = E_i - E_f - hbar w_c."""
    nf, ni = amp2.shape
    kT = KB * T_K
    k = 0.5 * (g_ueV / 1000.0) ** 2 * amp2 * optical_rates.rate(np.abs(gain))       # the downhill direction
    down = k * np.exp(np.minimum(gain, 0.0) / kT)                                   # i -> f
    back = k * np.exp(-np.maximum(gain, 0.0) / kT)                                  # f -> i
    K = np.zeros((ni + nf, ni + nf))
    K[:ni, :ni] = G_i.T
    K[ni:, ni:] = G_f.T
    K[ni:, :ni] = down
    K[:ni, ni:] = back.T
    K[np.diag_indices(ni + nf)] -= K.sum(0)
    K[np.arange(ni), np.arange(ni)] -= leak_ueV / 1000.0 / HBAR
    K[np.arange(ni, ni + nf), np.arange(ni, ni + nf)] -= kappa_int_ueV / 1000.0 / HBAR
    return K


def _evolve(K, energies, T_K, P0, ni, t_ps):
    """(photon, electron) probabilities at t_ps. energies are the state energies, the photon's included in the final
    ones: detailed balance makes K similar to a symmetric matrix, so the evolution is exact for every t."""
    d = np.exp(-(energies - energies.min()) / (2.0 * KB * T_K))     # square root of the equilibrium weights
    S = np.sqrt(K * K.T)
    np.fill_diagonal(S, np.diag(K))
    w, v = np.linalg.eigh(S)
    w = np.where(w > -1e-10, 0.0, w)
    c = v.T @ (P0 / d)
    mode = np.exp(np.outer(t_ps, w)) * c
    return mode @ (d[ni:] @ v[ni:]), mode @ (d[:ni] @ v[:ni])


class _System:
    """Jumps of every spin sector of N holes, ready for any cavity energy."""

    def __init__(self, states, N, T_K, S, ecut_meV=None, weight_min=1e-4):
        kT = KB * T_K
        ecut = max(60.0, 7.0 * kT) if ecut_meV is None else ecut_meV
        e0 = states._ground(N, True)
        Z = states.partition(N, T_K, True)
        self.T_K, self.blocks, self.static = T_K, [], 0.0
        for nu in states._sectors(N):
            ei, vi = states.sector(N, nu, True)
            p = np.exp(-(ei - e0) / kT) / Z
            I = np.nonzero(ei - e0 < ecut)[0]
            if p.sum() < weight_min or not I.size:
                continue
            F = []
            if nu:
                ef, vf = states.sector(N - 1, nu - 1, False)
                F = np.nonzero(ef - states._ground(N - 1, False) < ecut + 40.0)[0]
            if not len(F):
                self.static += p[I].sum()               # no hole of the recombining spin: no photon
                continue
            G_i = _jump_matrix(ei[I], vi[:, I], nu, N - nu, S, T_K)
            G_f = _jump_matrix(ef[F], vf[:, F], nu - 1, N - nu, S, T_K)
            amp2 = _amplitudes(vf[:, F], nu, N - nu, vi[:, I]) ** 2
            self.blocks.append((ei[I], ef[F], G_i, G_f, amp2, p[I]))
        # photon energy that cavity_meV = 0 stands for: E0(6, e) - E0(5)
        self.reference = states._ground(6, True) - states._ground(5, False)

    def run(self, optical_rates, cavity_meV, t_ps, g_ueV, kappa_int_ueV, leak_ueV):
        t = np.atleast_1d(np.asarray(t_ps, dtype=float))
        hw = self.reference + cavity_meV
        photon = np.zeros(t.size)
        electron = self.static * np.exp(-leak_ueV / 1000.0 / HBAR * t)
        for ei, ef, G_i, G_f, amp2, p in self.blocks:
            gain = ei[None] - ef[:, None] - hw
            K = _cycle_matrix(G_i, G_f, amp2, gain, optical_rates, self.T_K, g_ueV, kappa_int_ueV, leak_ueV)
            P0 = np.concatenate([p, np.zeros(ef.size)])
            ph, el = _evolve(K, np.concatenate([ei, ef + hw]), self.T_K, P0, ei.size, t)
            photon += ph
            electron += el
        return photon, electron


def stored_photons(states, N, T_K, optical_rates, cavity_meV, t_ps, *, layer=None, g_ueV=289.0, kappa_int_ueV=1.0,
                   leak_ueV=0.2, ecut_meV=None, weight_min=1e-4):
    """(photon, electron): probability of one stored photon and of the electron still unused, at the times t_ps after
    the electron reaches a thermal dot with N holes.

    cavity_meV is the cavity energy relative to E0(6, e) - E0(5), the scale of lines(6), for every N. optical_rates is
    a HopRates with phonon_factor 1 and extra_width_meV 0.1. Phonons of InP plus the layer at its nominal density.
    States above ecut_meV (default max(60, 7 k_B T)) and spin sectors below weight_min are left out [A: numerical].
    """
    if N not in (5, 6, 7):
        raise ValueError(f"N must be 5, 6 or 7, got {N!r}")
    sc._positive("T_K", T_K)
    if not isinstance(optical_rates, osm.HopRates):
        raise ValueError(f"optical_rates must be a HopRates, got {type(optical_rates).__name__}")
    sc._finite("cavity_meV", cavity_meV)
    sc._nonneg("t_ps", t_ps)
    for name, v in (("g_ueV", g_ueV), ("kappa_int_ueV", kappa_int_ueV), ("leak_ueV", leak_ueV)):
        sc._nonneg(name, v)
    if layer is not None:
        _check_layer(layer, states.height_nm)
    resp = None if layer is None else response(layer, T_K)
    system = _System(states, N, float(T_K), _tensor(states, float(T_K), resp, "InP"), ecut_meV, weight_min)
    return system.run(optical_rates, cavity_meV, t_ps, g_ueV, kappa_int_ueV, leak_ueV)


# ------------------------------------------------------------------ Part E: density under the dot and the electrons

@lru_cache(maxsize=16)
def density_under_dot(layer, T_K, dot_charge=6.0, injector_charge=2.0, injector_distance_nm=12.0, *,
                      dot_height_nm=5.0, charge_length_nm=4.5, transition_length_nm=None):
    """(r_nm, density_cm2, felt_cm2): finite-temperature Thomas-Fermi density of the layer under the dot pair.

    The layer sees dot_charge holes at layer.distance_nm (positive: repels) and injector_charge electrons a further
    injector_distance_nm away, Gaussian clouds of density width charge_length_nm [A], and its own Hartree potential.
    felt is the density weighted with the squared potential of the p -> s transition charge of a dot of oscillator
    length transition_length_nm (default charge_length_nm) [A: local density].
    """
    _check_layer(layer, dot_height_nm)
    sc._positive("T_K", T_K)
    sc._nonneg("dot_charge", dot_charge)
    sc._nonneg("injector_charge", injector_charge)
    sc._nonneg("injector_distance_nm", injector_distance_nm)
    sc._positive("charge_length_nm", charge_length_nm)
    l_t = charge_length_nm if transition_length_nm is None else transition_length_nm
    sc._positive("transition_length_nm", l_t)
    C = _COULOMB / layer.eps_r
    n0, m, d = layer.density_cm2 * 1e-14, layer.mass, layer.distance_nm
    R, nr, nq = 160.0, 640, 500
    r = (np.arange(nr) + 0.5) * R / nr
    q = (np.arange(nq) + 0.5) * 2.5 / nq
    dq = q[1] - q[0]
    J = j0(np.outer(q, r))
    F = _fzz(q, layer.width_nm, layer.width_nm, 0.0)
    cloud = np.exp(-q * q * charge_length_nm**2 / 4.0)
    near = _fzz(q, dot_height_nm, layer.width_nm, d)
    far = _fzz(q, dot_height_nm, layer.width_nm, d + injector_distance_nm)
    vext = J.T @ (q * dq * C / q * cloud * (dot_charge * near - injector_charge * far))
    K = J * r * (R / nr) * 2.0 * np.pi
    kT = KB * T_K
    mu = _fermi_level(n0, m, T_K)
    dos = m / (2.0 * np.pi * _HB2_2M0)
    n = np.full(nr, n0)
    for _ in range(4000):
        vh = J.T @ ((K @ (n - n0)) * dq * C * F)
        new = dos * kT * np.logaddexp(0.0, (mu - vext - vh) / kT)
        step = np.abs(new - n).max()
        n = n + 0.03 * (new - n)
        if step < 1e-7:
            break
    f1 = np.abs(_form_factors(l_t, _Q, 0.0 * _Q)[0, 1])
    pot = j1(np.outer(r, _Q)) @ (_WQ * C * f1 * _fzz(_Q, dot_height_nm, layer.width_nm, d))
    weight = r * pot**2
    out = (r, n * 1e14, float((weight * n).sum() / weight.sum() * 1e14))
    for a in out[:2]:
        a.setflags(write=False)
    return out


def _pair_width(pair, height_nm, layer):
    return osm.lateral_width_nm(pair.U_ee_meV, height_nm, layer.eps_r)


def _screened(pair, resp, height_nm, barrier_nm):
    """DotPair with the static response of the layer. Injector A at 0, dot B at height + barrier, layer beyond."""
    layer = resp.layer
    l = _pair_width(pair, height_nm, layer)
    lh = _HOLE_L * l
    zB = height_nm + barrier_nm
    zL = zB + layer.distance_nm
    x, w = np.polynomial.legendre.leggauss(80)
    q, w = (x + 1.0) * 1.5, w * 1.5
    v = 2.0 * np.pi * _COULOMB / layer.eps_r / q
    chi = resp.static(q)

    def shift(l1, l2, z1, z2):                  # screened minus bare energy of two Gaussian charges
        F1 = _fzz(q, height_nm, layer.width_nm, z1 - zL)
        F2 = _fzz(q, height_nm, layer.width_nm, z2 - zL)
        g = np.exp(-q * q * (l1**2 + l2**2) / 4.0)
        return float((q * w / (2.0 * np.pi) * v * v * chi * F1 * F2 * g).sum())

    AA, BB, AB = shift(l, l, 0.0, 0.0), shift(l, l, zB, zB), shift(l, l, 0.0, zB)
    return replace(pair, U_inj_meV=pair.U_inj_meV + AA, U_ee_meV=pair.U_ee_meV + 0.5 * (AA + BB),
                   V_ee_meV=pair.V_ee_meV + AB, U_eh_meV=pair.U_eh_meV + shift(l, lh, zB, zB) / pair.k_p,
                   V_eh_meV=pair.V_eh_meV + shift(l, lh, 0.0, zB))


@lru_cache(maxsize=4)
def _noise(pair, resp, height_nm, barrier_nm):
    layer = resp.layer
    l = _pair_width(pair, height_nm, layer)
    x, w = np.polynomial.legendre.leggauss(64)
    q, w = (x + 1.0) * 0.65, w * 0.65
    g = np.exp(-q * q * l * l / 4.0)
    B = g * _fzz(q, height_nm, layer.width_nm, -layer.distance_nm)
    A = g * _fzz(q, height_nm, layer.width_nm, -layer.distance_nm - height_nm - barrier_nm)
    coeff = q * w / (2.0 * np.pi) * (2.0 * np.pi * _COULOMB / layer.eps_r / q * (B - A)) ** 2 / (np.pi * HBAR)
    J = np.array([coeff @ resp.loss(q, e) for e in _E_HOP])
    J.setflags(write=False)
    return _E_HOP.copy(), J


def _check_pair_inputs(pair, layer, T_K, height_nm, barrier_nm):
    osm._check_pair(pair)
    _check_layer(layer, height_nm)
    sc._positive("T_K", T_K)
    sc._positive("barrier_nm", barrier_nm)
    sc._positive("k_p", pair.k_p)


def screened_pair(pair, layer, T_K, height_nm, barrier_nm=7.0) -> osm.DotPair:
    """The DotPair with all Coulomb energies screened by the layer (same tunnel coupling).

    The layer centre lies layer.distance_nm beyond the optical dot, on the far side from the injector.
    """
    _check_pair_inputs(pair, layer, T_K, height_nm, barrier_nm)
    return _screened(pair, response(layer, T_K), height_nm, barrier_nm)


def hop_noise(pair, layer, T_K, height_nm, barrier_nm=7.0):
    """(E_meV, J_per_ps): spectral density of the layer's density fluctuations seen by a hop between the two dots,
    for oneway_source.hop_rates(extra_density=...). Uses the unscreened pair for the width of the charges."""
    _check_pair_inputs(pair, layer, T_K, height_nm, barrier_nm)
    return _noise(pair, response(layer, T_K), height_nm, barrier_nm)


def layer_noise(width_nm, height_nm, layers, T_K):
    """(E_meV, J_per_ps) seen by a carrier that moves from dot A to dot B next to one or more charge layers.

    layers = ((layer, centre distance from A, centre distance from B), ...), each layer a HoleLayer (for a layer of
    electrons: its density, mass, thickness, collision width and eps). width_nm is the lateral width of the carriers,
    height_nm the dot height. The formula is that of hop_noise with the two potentials taken at the two distances,
    summed over the layers, on an energy grid that goes on to 170 meV [DR].
    """
    sc._positive("width_nm", width_nm)
    sc._positive("height_nm", height_nm)
    sc._positive("T_K", T_K)
    E = np.concatenate([_E_HOP, np.arange(100.0, 171.0, 1.0)])
    x, w = np.polynomial.legendre.leggauss(64)
    q, w = (x + 1.0) * 0.65, w * 0.65
    g = np.exp(-q * q * width_nm**2 / 4.0)
    J = np.zeros_like(E)
    for layer, from_A, from_B in layers:
        _check_layer(layer)
        sc._nonneg("distance from A", from_A)
        sc._nonneg("distance from B", from_B)
        resp = response(layer, T_K)
        B = g * _fzz(q, height_nm, layer.width_nm, -float(from_B))
        A = g * _fzz(q, height_nm, layer.width_nm, -float(from_A))
        coeff = q * w / (2.0 * np.pi) * (2.0 * np.pi * _COULOMB / layer.eps_r / q * (B - A)) ** 2 / (np.pi * HBAR)
        J = J + np.array([coeff @ resp.loss(q, e) for e in E])
    return E, J


# ------------------------------------------------------------------ the whole source

@dataclass(frozen=True)
class LayerSource:
    """One clock cycle. stored and leaving are photons per cycle, p1, p2, g2 the electron count, refill_ps the exit
    time of the final state of the chosen line, line_meV and cavity_meV on the scale of lines(6)."""
    stored: float
    leaving: float
    p1: float
    p2: float
    g2: float
    refill_ps: float
    line_weight: float
    line_meV: float
    cavity_meV: float
    lock_meV: float
    lock_bare_meV: float
    density_felt_cm2: float
    notes: tuple
    holes_at_photon: tuple = ()     # first photon by hole number 0..12, normalised
    # line weight that acts in the exchange: first slope of the six-hole rate model on the chosen cavity over
    # 0.5 g^2 R(0) [DR]
    line_weight_eff: float = float("nan")


def layer_source(ph, T_K, width_ueV, energies, height_nm, clock, layer, *, level_order="intermediate",
                 hole_gap_factor=0.5, barrier_nm=7.0, tunnel_meV=0.2, g_ueV=289.0, kappa_int_ueV=1.0, leak_ueV=0.2,
                 deplete=True, diameter_nm=None, lo=True, extra_width_meV=0.6, cutoff_meV=5.0,
                 p_electrons=None, hole_contact=None, injector_U_factor=1.0,
                 strongest_only=False) -> LayerSource:
    """One clock cycle of the one-way source with a hole layer next to the optical dot.

    ph, width_ueV and energies are those of the dot (SolvedDot.energies, meV). clock.levels_meV are used as given, so
    build them from screened_pair. Photons are read clock.open_delay_ps after the last step, over the arrival times
    of the electron and 5, 6, 7 holes; the cavity is tuned to the better of the two strongest lines, at 0 or -1 meV
    from it [A]. leaving = 0.955 stored, the ratio found in exact runs with a 50 ps opening to 83 ueV and 1 ueV loss
    [DR]. With deplete True the layer responds with the density felt by the p -> s transition under the dot.
    With lo True the electron hop also couples to the LO phonons (oneway_source.lo_modes, width of the charge from
    U_ee as in dot_pair, not screened by the layer [A]); diameter_nm None means 2.65 times that width [A]. The optical
    line has no LO term (a nearly neutral transition [A]). extra_width_meV and cutoff_meV are those of the electron
    hop in oneway_source.hop_rates. p_electrons replaces the injector's thermal numbers (see
    oneway_source.emptied_injector; with one electron build the clock with staircase(..., electrons=1)).
    hole_contact (oneway_source.HoleContact) keeps a two-way tunnel contact between the dot and a hole reservoir with
    a constant density of states [A] switched on during the electron count: the holes start in equilibrium with it
    (contact_holes of the screened pair, one electron when p_electrons weighs one over two) and jump with the rates
    given there [DR]. The two s holes stay [A]; the contact's level shift with the injector's voltage is left out, and
    so is the contact during the photon transfer [A].
    injector_U_factor is that of oneway_source.dot_pair (the injector's charging energy against the optical dot's).
    strongest_only True keeps only the strongest line of six holes, so the cavity is tuned to it at every hold time (the
    release model, line_release, places it there).
    """
    sc._positive("T_K", T_K)
    _check_layer(layer, height_nm)
    if level_order not in LEVEL_ORDERS:
        raise ValueError(f"level_order must be one of {', '.join(LEVEL_ORDERS)}, got {level_order!r}")
    osm._check_clock(clock)
    for name, v in (("g_ueV", g_ueV), ("kappa_int_ueV", kappa_int_ueV), ("leak_ueV", leak_ueV)):
        sc._nonneg(name, v)
    sc._nonneg("tunnel_meV", tunnel_meV)
    T_K = float(T_K)
    bare = replace(osm.dot_pair(energies, height_nm, barrier_nm, hole_gap_factor, eps_r=layer.eps_r,
                                injector_U_factor=injector_U_factor), tunnel_meV=tunnel_meV)
    states = hole_states(float(energies["U_hh"]), bare.hole_gap_meV, float(height_nm), *LEVEL_ORDERS[level_order],
                         eps_r=layer.eps_r)
    notes = [f"leaving = {_OPENING} stored [DR]: exact runs, 50 ps opening to 83 ueV, 1 ueV loss"]
    felt = layer.density_cm2
    if deplete:
        r, n, felt = density_under_dot(layer, T_K, injector_distance_nm=float(height_nm + barrier_nm),
                                       dot_height_nm=float(height_nm), transition_length_nm=states.length_nm)
        if n[0] < 0.5 * layer.density_cm2:
            notes.append(f"the dot depletes the layer: {n[0]:.2e} cm^-2 at the centre under it, below half of the "
                         f"nominal {layer.density_cm2:.2e}")
    resp = response(layer, T_K, felt)
    modes = None
    if lo:
        length = osm.lateral_width_nm(bare.U_ee_meV, height_nm, layer.eps_r)
        if diameter_nm is None:
            diameter_nm = 2.65 * length
            notes.append(f"diameter_nm not given: {diameter_nm:.1f} nm (2.65 x the charge width) for the LO modes")
        modes = osm.lo_modes(length, height_nm, diameter_nm, barrier_nm)
        notes.append("LO phonons in the electron hop, none on the optical line (nearly neutral transition) [A]")

    # electrons
    pair = _screened(bare, resp, height_nm, barrier_nm)
    rates = osm.hop_rates(ph, T_K, width_ueV, extra_width_meV, cutoff_meV,
                          extra_density=_noise(bare, resp, height_nm, barrier_nm), lo_modes=modes)
    p_e = osm.shell_numbers(bare.U_inj_meV, bare.inj_gap_meV, T_K, 2) if p_electrons is None else p_electrons
    if hole_contact is None:
        p_h = osm.shell_numbers(bare.U_hh_meV, bare.hole_gap_meV, T_K, 6)
    else:
        osm._check_contact(hole_contact)
        given = None if p_electrons is None else osm._distribution("p_electrons", p_electrons)
        electrons = 1 if given is not None and given[1] > given[2] else 2
        if hole_contact.fermi_meV is None:
            hole_contact = replace(hole_contact, fermi_meV=osm.middle_meV(pair, electrons))
        p_h = osm.contact_holes(pair, hole_contact, T_K, electrons)
    count = osm.count(pair, rates, clock, p_e, p_h, hole_contact=hole_contact)
    t_arrive, arrive = osm.arrivals(pair, rates, clock, p_e, p_h, hole_contact=hole_contact)
    by_holes = arrive.sum(0)
    by_holes = by_holes / by_holes.sum() if by_holes.sum() > 0 else by_holes
    if hole_contact is not None:
        notes.append(f"hole contact always on, {hole_contact.tau_ps:g} ps: the photon is made with six holes in "
                     f"{by_holes[6]:.0%} of the cases")

    # holes and photons
    optical = osm.hop_rates(ph, T_K, width_ueV, extra_width_meV=0.1, cutoff_meV=cutoff_meV, phonon_factor=1.0)
    S = _tensor(states, T_K, resp, "InP")
    lines = states.lines(6)
    if not lines:
        raise ValueError("energies give no emission line with weight above 0.05")
    lines = ([x for x in lines if x[1] > 0.1] or lines)[:1 if strongest_only else 2]
    wait = np.clip(len(clock.levels_meV) * clock.hold_ps + clock.open_delay_ps - t_arrive, 0.0, None)
    trials = [(line, line[0] + det) for line in lines for det in _CAVITY_DETUNINGS]
    stored = np.zeros(len(trials))
    for N in (6, 5, 7):
        if arrive[:, N].sum() < 3e-3:
            continue
        system = _System(states, N, T_K, S, ecut_meV=max(55.0, 5.5 * KB * T_K))
        for i, (_, cavity) in enumerate(trials):
            photon = system.run(optical, cavity, wait, g_ueV, kappa_int_ueV, leak_ueV)[0]
            stored[i] += arrive[:, N] @ photon
    best = int(np.argmax(stored))
    line, cavity = trials[best]
    first_ps = 0.01
    slope = _System(states, 6, T_K, S, ecut_meV=max(55.0, 5.5 * KB * T_K)).run(
        optical, cavity, [first_ps], g_ueV, kappa_int_ueV, leak_ueV)[0][0] / first_ps
    full = 0.5 * (g_ueV * 1e-3) ** 2 * optical.rate(0.0)
    refill = _exit_times(states, T_K, S, [line])[0][2]
    return LayerSource(stored=float(stored[best]), leaving=float(_OPENING * stored[best]), p1=count.p1, p2=count.p2,
                       g2=count.g2, refill_ps=refill, line_weight=line[1], line_meV=line[0], cavity_meV=float(cavity),
                       lock_meV=pair.lock_meV, lock_bare_meV=bare.lock_meV, density_felt_cm2=float(felt),
                       notes=tuple(notes), holes_at_photon=tuple(float(x) for x in by_holes),
                       line_weight_eff=float(slope / full) if full > 0.0 else float(line[1]))
