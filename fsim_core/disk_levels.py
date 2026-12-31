"""Calculated levels of one flat disk dot: electrons with a mass that grows with the energy, holes with the axial
four-band Luttinger-Kohn matrix, strain of a disk (not of a film), and the photon energy and charging energies of the
same dot. Model calculation on an idealised disk; no dot of these designs has been measured.

Dot: InAs, InAs(x)P, InGaAsP or InAs(1-x)Sb(x). Host (matrix and barrier): InP or In0.52Al0.48As, on InP.

Method [DR]
  * Grid: finite differences in z with hard walls; orthonormal Bessel functions J_m(k_n r) in a cylinder of radius
    R + extra, with every operator in weak form. The state of angular number m (electrons) or total angular momentum
    F (holes) is axially symmetric about the growth axis.
  * Electrons: one band with the inverse mass of the three-band Kane model at the energy of the state (strained band
    edges of a spheroid-like island, materials.eshelby_shear_factor), solved self-consistently in the energy. The
    remote-band part of the inverse mass is fixed so that the unstrained band edge mass is the tabulated one.
  * Holes: four bands (J = 3/2, 1/2, -1/2, -3/2) with Burt-Foreman operator order, H = [[P+Q, -S, R, 0],
    [-S+, P-Q, 0, R], [R+, 0, P-Q, S], [0, R+, S+, P+Q]] x hbar^2 / 2 m0, and the strain of a stiffness-matched disk
    in an isotropic medium (nu = 0.3 class [A]). Component J of the state F carries the angular number F - J. Every
    hole level is two-fold (F and -F), so each is listed once, with F > 0. F = 1/2 to 7/2 are solved.
  * The barrier's Luttinger numbers follow the gap of the alloy (host_material).
  * Coupling of the hole levels of two stacked dots (hole_coupling): the four-band ground states F = 3/2 of each dot,
    solved in its own dot in the field of the stored electrons and in the electric field, with the strain of both
    dots, over the band-edge well of one of them. CALCULATED, not measured.
  * Coulomb energies from the solved wave functions [DR], permittivity 12.5 [E]: the density of each state on the grid
    (r, z), electrons s, p (m = 1), d (m = 2) and the four-component hole ground state,
        U_ab = C integral dq sum_zz' F_a(q,z) F_b(q,z') exp(-q |z - z' - d|),   F(q,z) = integral r dr rho(r,z) J0(q r),
    C = e^2 / (4 pi eps0 eps_r). Exchange of two electron states: the same with f_a f_b and J_M, M = |m_a - m_b| (both
    signs of m). ShellFactors holds the shell means over spin and shell; a shell that is not bound keeps the oscillator
    value. No correlation and no image charges.

Photon energy with N electrons present before the recombination of one s electron with the s hole (N = 1 for the
neutral pair, stored = 0; N = stored for 2 or 6):

    E = E_gap(host) - B_e - B_h + [E_ee(N) - E_ee(N - 1)] - (N_s + 3/4 N_p) U_eh

E_ee(N) is the electron-electron energy of N electrons (s filled first, then p), with the pair factors of ShellFactors
(s-s 1, s-p and p-p means, exchange included) and the removed electron taken from the s shell; the final state holds no
hole, so it has no attraction [DR]. With the oscillator values (s-p 5/8, p-p 5/8, hole_p 3/4) therefore
    N = 1:  - U_eh
    N = 2:  + U_ee - 2 U_eh
    N = 6:  + 3.5 U_ee - 5 U_eh
(1 + 4 x 5/8 = 3.5; 2 + 4 x 3/4 = 5: a p electron attracts the s hole with 3/4 of U_eh, equal oscillator orbitals).
The calculated factors of the solved dot replace 5/8 and 3/4.

Units: energies meV, lengths nm, T kelvin. B_e, B_h are depths below (electrons) and above (holes) the host's band
edges, positive = bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.optimize import brentq
from scipy.special import j0, jv, jn_zeros

from . import materials as M

HC_MEV_NM = 1239841.98                       # h c [meV nm]
_H2M = 38.09982                              # hbar^2 / 2 m0 [meV nm^2]
_COULOMB = 1439.96448 / 12.5                 # [E] e^2 / (4 pi eps0 eps_r) [meV nm], eps_r = 12.5
_CELL_NM = 0.22                              # [A] z cell aimed at inside the dot: halving it moves a level < 1 meV
_MIN_CELLS = 9                               # [A] least number of cells across the dot
_PAD_NM = 6.0                                # [A] barrier kept above and below the dot before the hard wall
_EXTRA_NM = 8.0                              # [A] cylinder radius beyond the dot radius
_NB_HOLE, _NB_ELECTRON = 18, 22              # [A] radial basis functions
_HOLE_F = (0.5, 1.5, 2.5, 3.5)
_HOLE_STATES_PER_F = 3
_HOLE_LEVELS = 8                             # levels kept
_J4 = (1.5, 0.5, -0.5, -1.5)
_SURFACE = (0.5, 1.0 / 6, -1.0 / 6, -0.5)    # [DR] weight of the interface term of the operator order, per J
_NR = 60                                     # [A: numerical] Gauss points of the radius inside and outside the dot
_NQ, _QMAX = 64, 5.0                         # [A: numerical] Gauss points and end (1/nm) of the Coulomb q integral
_COULOMB_MIN_CELLS = 17                      # [A: numerical] thin dots: with 9 cells U_hh still moved by 0.24 meV
# E_P, Kane matrix element [eV]; InSb 23.3 and GaSb 27.0 [V] Vurgaftman, Meyer, Ram-Mohan, JAP 89, 5815 (2001); the
# others are the same compilation's values as used by the source calculation, not re-read [A]
_EP_EV = {"InAs": 21.5, "InSb": 23.3, "InP": 20.7, "AlAs": 21.1, "GaAs": 28.8, "GaSb": 27.0, "GaP": 31.4}
COMPOSITION_Y_RANGE = (0.2, 1.0)             # [A] arsenic content searched by design_arsenic, as dot_levels
HOSTS = ("InP", "InAlAs")                    # InAlAs = In0.52Al0.48As
DESIGN_HEIGHT_RANGE_NM = (1.5, 9.0)          # [A] heights searched by design_height
_STORED = (0, 2, 6)
_MONOLAYER_NM = 0.2935                       # nm, one atomic layer
_COUPLE_PAD_NM = 4.0                         # [A] the grid of dot A reaches this far beyond the far face of dot B
_COUPLE_PAD_B_NM = 10.0                      # [A] barrier around dot B on its own grid
_DOWNHILL_NM = 8.0                           # [A] the field's potential stops falling this far from the dot's centre
_LINED_UP_MEV = 0.5                          # [A] the levels of the two dots meet within this
_IN_DOT = 0.4                                # [A] least share of a ground hole state inside (and 1 nm around) its dot
_BARRIER_RANGE_NM = (3.0, 14.0)              # [A] barrier thicknesses of barrier_for_coupling
_BARRIER_PROBE_NM = (5.0, 9.0)               # [A] its first two solved barriers


# ------------------------------------------------------------------ materials
def dot_material(dot, T: float = 77.0) -> M.Material:
    """Material of a dot given as "InAs", ("InAsP", x_as), ("InGaAsP", x_ga, y_as),
    ("InAsSb", x_sb[, gap_bowing_eV, valence_bowing_eV]) or ("InGaAsSb", x_ga, x_sb)."""
    if dot == "InAs" or dot == ("InAs",):
        return M.binary("InAs")
    kind, *x = dot
    if kind == "InAsP":
        return M.InAsP(*x)
    if kind == "InGaAsP":
        return M.InGaAsP(*x)
    if kind == "InAsSb":
        return M.InAsSb(x[0], T, *x[1:])
    if kind == "InGaAsSb":
        return M.InGaAsSb(x[0], x[1], T)
    raise ValueError(f"unknown dot material {dot!r}")


def host_material(host: str) -> M.Material:
    """Material of the host, a new object at every call. For In0.52Al0.48As the Luttinger numbers follow the gap of the
    alloy [DR]: g1 = r1 + E_P / (3 E_g), g2 = r2 + E_P / (6 E_g), g3 = r3 + E_P / (6 E_g), where r_i is the binary's
    number less the same Kane part at the binary's gap, averaged over AlAs and InAs with the composition, E_P is
    averaged in the same way and E_g is the alloy's gap at 0 K. Reason: Vurgaftman, Meyer, Ram-Mohan, JAP 89, 5815
    (2001), p. 5838, advises against mixing the Luttinger numbers linearly [V, read by a worker]."""
    if host not in HOSTS:
        raise ValueError(f"unknown host {host!r} (allowed: {', '.join(HOSTS)})")
    if host == "InP":
        return M.binary("InP")
    m = M.AlInAs(0.48)
    total = sum(m.composition.values())

    def mean(value):
        return sum(f * value(b) for b, f in m.composition.items()) / total

    ep, gap = mean(lambda b: _EP_EV[b]), M.bandgap(m, 0.0)
    p = dict(m.p)
    for name, k in (("g1", 3), ("g2", 6), ("g3", 6)):
        remote = mean(lambda b: getattr(M.BINARIES[b], name) - _EP_EV[b] / (k * M.BINARIES[b].Eg_G))
        p[name] = remote + ep / (k * gap)
    return replace(m, p=p, tag="DR")


def _substrate() -> M.Material:
    return M.binary("InP")


def _kane_energy_meV(m: M.Material) -> float:
    return 1e3 * sum(f * _EP_EV[b] for b, f in m.composition.items()) / sum(m.composition.values())


# ------------------------------------------------------------------ grid
class _Grid:
    """z cells (the dot faces fall between two nodes) and a radial Bessel basis with `nb` functions per angular number;
    the radial quadrature is split at the dot radius."""

    def __init__(self, height, radius, nb, refine=1, pad=_PAD_NM, extra=_EXTRA_NM, nr=_NR,
                 min_cells=_MIN_CELLS):
        cells = max(min_cells, int(round(height / _CELL_NM)) | 1) * refine
        self.h = height / cells
        margin = int(round(pad / self.h))
        self.nz = cells + 2 * margin
        self.z = -height / 2 - margin * self.h + (np.arange(self.nz) + 0.5) * self.h
        self.height, self.rad, self.Rw, self.nb = height, radius, radius + extra, nb
        x, w = np.polynomial.legendre.leggauss(nr)
        self.r = np.r_[(x + 1) / 2 * radius, radius + (x + 1) / 2 * (self.Rw - radius)]
        self.w = np.r_[w / 2 * radius, w / 2 * (self.Rw - radius)] * self.r
        self.inr = self.r < radius
        self.disk = (np.abs(self.z) < 0.5 * height).astype(float)      # 1 on the z nodes of the dot
        self._basis = {}

    def basis(self, m):
        """(k_n, norm, values on the radial nodes (nb, nr)) of angular number m."""
        m = int(round(m))
        if m not in self._basis:
            a = abs(m)
            k = jn_zeros(a, self.nb) / self.Rw
            norm = math.sqrt(2.0) / (self.Rw * np.abs(jv(a + 1, k * self.Rw)))
            sign = (-1.0) ** a if m < 0 else 1.0
            self._basis[m] = (k, norm, sign * norm[:, None] * jv(a, np.outer(k, self.r)))
        return self._basis[m]

    def at(self, m, r):
        k, norm, _ = self.basis(m)
        a = abs(int(round(m)))
        return ((-1.0) ** a if m < 0 else 1.0) * norm[:, None] * jv(a, np.outer(k, r))

    def lower(self, m):
        """f' + m f / r = k J_(m-1)."""
        k, norm, _ = self.basis(m)
        return (norm * k)[:, None] * jv(int(round(m)) - 1, np.outer(k, self.r))

    def raised(self, m):
        """-(f' - m f / r) = k J_(m+1)."""
        k, norm, _ = self.basis(m)
        return (norm * k)[:, None] * jv(int(round(m)) + 1, np.outer(k, self.r))

    def overlap(self, a, b, inside):
        """Radial integral of a_i b_j over the dot radius (inside) or the whole cylinder."""
        return (a * (self.w * self.inr if inside else self.w)) @ b.T


def _flux_z(grid, a):
    """kz a kz in flux form, hard walls."""
    h = grid.h
    mean = 0.5 * (a[:-1] + a[1:]) / h**2
    diag = np.zeros(grid.nz)
    diag[:-1] += mean
    diag[1:] += mean
    diag[0] += a[0] / h**2
    diag[-1] += a[-1] / h**2
    return sp.diags([diag, -mean, -mean], [0, 1, -1])


def _d_dz(grid):
    off = np.ones(grid.nz - 1) / (2 * grid.h)
    return sp.diags([off, -off], [1, -1])


def _potential(grid, V, m):
    """Matrix of a potential given on the nodes (nr, nz), order (z, radial function)."""
    f = grid.basis(m)[2]
    return sp.block_diag([(f * (grid.w * V[:, i])) @ f.T for i in range(grid.nz)])


def _lowest(grid, A, k, sigma):
    """k eigenstates next to sigma, sorted by energy; the matrix is reordered slice by slice so that its factors stay
    small."""
    nc = A.shape[0] // (grid.nz * grid.nb)
    perm = np.arange(nc * grid.nz * grid.nb).reshape(nc, grid.nz, grid.nb).transpose(1, 0, 2).ravel()
    Q = A[perm][:, perm].tocsc()
    n = Q.shape[0]
    lu = sl.splu(Q - sigma * sp.identity(n, format="csc"), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                 options=dict(SymmetricMode=True))
    e, v = sl.eigsh(Q, k=k, sigma=sigma, which="LM", tol=1e-10, OPinv=sl.LinearOperator(Q.shape, lu.solve))
    order = np.argsort(e)
    u = np.empty_like(v)
    u[perm] = v
    return e[order], u[:, order]


def _radii(grid, v, ms):
    """(rms in-plane radius, rms height) of a state whose components have the angular numbers ms."""
    c = v.reshape(len(ms), grid.nz, grid.nb)
    density = sum((c[i] @ grid.basis(m)[2]) ** 2 for i, m in enumerate(ms)) * grid.w      # (nz, nr)
    total = density.sum()
    r2 = (density.sum(axis=0) * grid.r**2).sum() / total
    z2 = (density.sum(axis=1) * grid.z**2).sum() / total
    return math.sqrt(r2), math.sqrt(z2)


# ------------------------------------------------------------------ electrons
def _remote_part(m) -> float:
    """Remote-band part of the inverse mass that gives the tabulated mass at the unstrained band edge [DR]. The table
    holds for 0 K, so the gap is taken there: the part stays fixed and the mass falls with the gap when it is warmer."""
    ev, ec = (1e3 * x for x in M.band_edges(m, 0.0))
    gap, dso = ec - ev, 1e3 * m.p["d_so"]
    return 1 / m.p["m_e"] - _kane_energy_meV(m) / 3 * (2 / gap + 1 / (gap + dso))


class _Edge:
    """Band edges of the dot (strained, meV, common scale) or of the host, and the inverse mass at an energy
    [DR, Kane]. shear is the share of the biaxial film's shear strain that the dot keeps; None = unstrained."""

    def __init__(self, m, T, shear):
        ev, ec = (1e3 * x for x in M.band_edges(m, T))
        dso = 1e3 * m.p["d_so"]
        self.ep = _kane_energy_meV(m)
        self.remote = _remote_part(m)
        if any(b.endswith("Sb") for b in m.composition):
            # [DR] the tabulated mass of InAsSb belongs to the older gap bowing (0.67 eV); with the measured gap it
            # would make the electron far too heavy. The remote-band part is averaged over the pure compounds instead,
            # in InGaAsSb too
            self.remote = sum(f * _remote_part(M.binary(b)) for b, f in m.composition.items())
        if shear is None:
            self.c, self.hh, self.lh, self.so = ec, ev, ev, ev - dso
        else:
            sub = _substrate()
            w = M.offsets(m, sub, sub, T, shear_factor=shear).well
            self.c, self.hh, self.lh = 1e3 * w.E_c, 1e3 * w.E_hh, 1e3 * w.E_lh
            self.so = 1e3 * (w.E_hh + w.E_lh) / 2 - dso

    def inverse_z(self, E):
        return self.remote + self.ep * (2 / 3 / (E - self.lh) + 1 / 3 / (E - self.so))

    def inverse_r(self, E):
        return self.remote + self.ep * (0.5 / (E - self.hh) + 1 / 6 / (E - self.lh) + 1 / 3 / (E - self.so))


def electron_level(host, dot, height_nm, diameter_nm, T, m=0, index=0, *, constant_mass=False, strain=True,
                   refine=1, pad=_PAD_NM, extra=_EXTRA_NM):
    """(depth below the host's conduction edge [meV], rms in-plane radius, rms height) of the electron level number
    `index` with angular number m. constant_mass: the tabulated band edge masses at every energy. strain=False: no
    strain."""
    depth, grid, v = _electron_solve(host, dot, height_nm, diameter_nm, T, m, index, constant_mass=constant_mass,
                                     strain=strain, refine=refine, pad=pad, extra=extra)
    return (depth, *_radii(grid, v, [m]))


def _electron_solve(host, dot, height_nm, diameter_nm, T, m=0, index=0, *, constant_mass=False, strain=True, refine=1,
                    pad=_PAD_NM, extra=_EXTRA_NM, nr=_NR, min_cells=_MIN_CELLS):
    """(depth, grid, coefficients in the radial basis, order (z, radial function)) of electron_level's state."""
    R = 0.5 * diameter_nm
    hm, dm = host_material(host), dot_material(dot, T)
    shear = M.eshelby_shear_factor(height_nm / diameter_nm) if strain else None   # semi-axes: half the height, R [DR]
    a, b = _Edge(dm, T, shear), _Edge(hm, T, None)
    grid = _Grid(height_nm, R, _NB_ELECTRON, refine, pad, extra, nr, min_cells)
    f = grid.basis(m)[2]
    q = m * f / grid.r
    df = grid.lower(m) - q

    def kinetic(inside):
        return grid.overlap(df, df, inside) + grid.overlap(q, q, inside)

    dk, one = grid.disk, np.ones(grid.nz)
    identity, inside_z = sp.identity(grid.nz), sp.diags(dk)
    step = b.c - a.c
    if step <= 0.0:
        raise ValueError("the dot does not bind electrons: its conduction edge is not below the host's")
    E = a.c + 0.35 * step
    share, before = 0.8, 0.0                    # damping of the energy iteration, halved when it overshoots
    for _ in range(60):
        if constant_mass:
            iz = ir = 1 / dm.p["m_e"]
            oz = orr = 1 / hm.p["m_e"]
        else:
            iz, ir, oz, orr = a.inverse_z(E), a.inverse_r(E), b.inverse_z(E), b.inverse_r(E)
        A = _H2M * (orr * sp.kron(identity, kinetic(False)) + (ir - orr) * sp.kron(inside_z, kinetic(True))
                    + oz * sp.kron(_flux_z(grid, one), grid.overlap(f, f, False))
                    + sp.kron(_flux_z(grid, np.where(dk > 0, iz, oz)) - _flux_z(grid, oz * one),
                              grid.overlap(f, f, True))) - step * sp.kron(inside_z, grid.overlap(f, f, True))
        e, v = _lowest(grid, A.tocsc(), index + 1, -step * 1.05)
        energy = b.c + e[index]
        miss = energy - E
        if abs(miss) < 1e-3:
            break
        if miss * before < 0.0 and abs(miss) > 0.5 * abs(before):
            share *= 0.5
        E, before = E + share * miss, miss
    else:
        raise ValueError("the electron level did not converge in the energy")
    return -float(e[index]), grid, v[:, index]


# ------------------------------------------------------------------ holes
def _shear_of_disk(grid, rad=None, height=None, centre=0.0):
    """(e_zz - e_par) of a disk inclusion over the value of a biaxial film inside, on the nodes (nr, nz), for a
    stiffness-matched isotropic medium [DR]: film 1, sphere 0, outside on the axis of a sphere -(R/z)^3. The disk is
    the grid's own, or one of radius `rad` and `height` on the same axis at z = `centre`."""
    rad, height = grid.rad if rad is None else rad, grid.height if height is None else height
    q = (np.arange(6000) + 0.5) * 0.02
    J = j0(np.outer(grid.r, q)) * jv(1, q * rad) * 0.02 * 0.5 * rad
    Z, h = np.abs(grid.z - centre), 0.5 * height
    inside = Z < h
    P = np.where(inside,
                 -(J @ (np.exp(-np.outer(q, np.abs(h - Z))) + np.exp(-np.outer(q, h + Z)))),
                 J @ (np.exp(-np.outer(q, np.abs(Z - h))) - np.exp(-np.outer(q, Z + h))))
    return -1.5 * P - 0.5 * (inside[None] & (grid.r < rad)[:, None])


def _cloud(grid, length, kind, height, eps_r=12.5, centre=0.0):
    """Potential energy (meV) of a unit charge in the field of a unit charge cloud at z = `centre` (0 = the dot centre),
    on the nodes (nr, nz): in-plane density exp(-r^2/l^2) (s) or r^2 exp(-r^2/l^2) (p), cos^2 along z over
    `height`."""
    x, w = np.polynomial.legendre.leggauss(80)
    q, wq = (x + 1) / 2 * 8.0 / length, w / 2 * 8.0 / length
    u = (np.arange(24) + 0.5) / 24 - 0.5
    wu = np.cos(np.pi * u) ** 2
    wu /= wu.sum()
    a = q * q * length * length / 4
    form = np.exp(-a) * (1.0 if kind == "s" else 1.0 - a)
    Z = np.exp(-q[:, None, None] * np.abs((grid.z - centre)[None, :, None] - u[None, None] * height)) @ wu
    return 1439.96448 / eps_r * (j0(np.outer(grid.r, q)) * (wq * form)) @ Z


def _hole_edges(grid, dm, hm, T, strain, partner=None):
    """Heavy and light hole edge energies (nr, nz), meV, positive = towards the gap of the hole (away from binding);
    zero at the host's unstrained valence edge. partner = (centre z, height, diameter, material) of a second dot on the
    same axis: its shear strain is added (with strain only)."""
    offset = M.offsets(dm, hm, _substrate(), T).well
    av0 = 1e3 * (dm.p["vbo"] - hm.p["vbo"])
    av = av0 + (1e3 * (-dm.p["a_v"]) * offset.tr_eps if strain else 0.0)
    Df = (offset.eps_perp - offset.eps_par) if strain else 0.0
    dso_d, dso_h = 1e3 * dm.p["d_so"], 1e3 * hm.p["d_so"]
    inside = grid.inr[:, None] & (grid.disk > 0)[None]
    G = _shear_of_disk(grid) if strain else np.zeros((grid.r.size, grid.nz))
    Qi, Qo = 1e3 * dm.p["b"] * Df * G, 1e3 * hm.p["b"] * Df * G
    if strain and partner is not None:
        centre, height, diameter, pm = partner
        other = M.offsets(pm, hm, _substrate(), T).well
        S = (other.eps_perp - other.eps_par) * _shear_of_disk(grid, 0.5 * diameter, height, centre)
        Qi, Qo = Qi + 1e3 * dm.p["b"] * S, Qo + 1e3 * hm.p["b"] * S

    def light(Q, d):
        return -d / 2 + Q / 2 + 0.5 * np.sqrt(d * d + 2 * d * Q + 9 * Q * Q)

    VH = np.where(inside, -(av - Qi), Qo)
    VL = np.where(inside, -(av + light(Qi, dso_d)), -light(Qo, dso_h))
    return VH, VL


def _hole_matrix(grid, F, dm, hm, edges, V, coupled):
    """Four-band matrix of the state F, order (component, z, radial function)."""
    VH, VL = edges
    dk, D = grid.disk, _d_dz(grid)
    ms = [int(round(F - J)) for J in _J4]
    out = tuple(hm.p[k] for k in ("g1", "g2", "g3"))
    ins = tuple(dm.p[k] for k in ("g1", "g2", "g3"))

    def n_minus(g1, g2, g3):
        return g1 - 2 * g2 + 1.0

    def n_plus(g1, g2, g3):
        return 6 * g3 - n_minus(g1, g2, g3)

    def n_diff(*g):
        return n_plus(*g) - n_minus(*g)

    def g_mean(g1, g2, g3):
        return 0.5 * (g2 + g3)

    def on_z(x):
        return sp.diags(np.broadcast_to(x, grid.nz).astype(float))

    B = [[None] * 4 for _ in range(4)]
    for i, m in enumerate(ms):
        heavy = i in (0, 3)
        f, lower = grid.basis(m)[2], grid.lower(m)
        q = m * f / grid.r
        df = lower - q
        in_plane = (lambda g: g[0] + g[1]) if heavy else (lambda g: g[0] - g[1])
        along_z = (lambda g: g[0] - 2 * g[1]) if heavy else (lambda g: g[0] + 2 * g[1])
        ko, zo = (np.broadcast_to(x, grid.nz).astype(float) for x in (in_plane(out), along_z(out)))
        ki, zi = in_plane(ins), along_z(ins)

        def kinetic(inside):
            return grid.overlap(df, df, inside) + grid.overlap(q, q, inside)

        A = _H2M * (sp.kron(on_z(ko), kinetic(False)) + sp.kron(on_z((ki - ko) * dk), kinetic(True))
                    + sp.kron(_flux_z(grid, zo), grid.overlap(f, f, False))
                    + sp.kron(_flux_z(grid, np.where(dk > 0, zi, zo)) - _flux_z(grid, zo), grid.overlap(f, f, True)))
        if coupled:
            edge = grid.at(m, np.array([grid.rad]))[:, 0]
            A = A + _H2M * _SURFACE[i] * m * sp.kron(on_z((n_diff(*out) - n_diff(*ins)) * dk), np.outer(edge, edge))
        U = VH if heavy else VL
        B[i][i] = A + _potential(grid, U if V is None else U + V, m)
    if coupled:
        c = _H2M

        def l_n_d(fun, i, j):
            L, R, n = grid.raised(ms[i]), grid.basis(ms[j])[2], fun(*out)
            return (sp.kron(on_z(n) @ D, grid.overlap(L, R, False))
                    + sp.kron(on_z((fun(*ins) - n) * dk) @ D, grid.overlap(L, R, True)))

        def d_n_l(fun, i, j):
            L, R, n = grid.basis(ms[i])[2], grid.lower(ms[j]), fun(*out)
            return (sp.kron(D @ on_z(n), grid.overlap(L, R, False))
                    + sp.kron(D @ on_z((fun(*ins) - n) * dk), grid.overlap(L, R, True)))

        B[0][1] = c / math.sqrt(3.0) * (l_n_d(n_plus, 0, 1) + d_n_l(n_minus, 0, 1))
        B[2][3] = -c / math.sqrt(3.0) * (d_n_l(n_plus, 2, 3) + l_n_d(n_minus, 2, 3))
        B[1][2] = c / 3.0 * (l_n_d(n_diff, 1, 2) - d_n_l(n_diff, 1, 2))
        for i, j in ((0, 2), (1, 3)):
            L, R, n = grid.raised(ms[i]), grid.lower(ms[j]), g_mean(*out)
            B[i][j] = c * math.sqrt(3.0) * (sp.kron(on_z(n), grid.overlap(L, R, False))
                                            + sp.kron(on_z((g_mean(*ins) - n) * dk), grid.overlap(L, R, True)))
        for i, j in ((0, 1), (2, 3), (1, 2), (0, 2), (1, 3)):
            B[j][i] = B[i][j].T
    return sp.bmat(B, format="csc")


def hole_states(host, dot, height_nm, diameter_nm, T, F, count=_HOLE_STATES_PER_F, *, cloud=None, strain=True,
                coupled=True, refine=1, pad=_PAD_NM, extra=_EXTRA_NM):
    """[(depth above the host's valence edge [meV], rms in-plane radius, rms height)] of the `count` deepest hole
    states of angular momentum F (-F gives the same). cloud = (rms in-plane radius of the electrons, number of stored
    electrons): their field, s shell of two and, with six, a p shell of four. coupled=False: no coupling between the
    four bands."""
    e, v, grid = _hole_solve(host, dot, height_nm, diameter_nm, T, F, count, cloud=cloud, strain=strain,
                             coupled=coupled, refine=refine, pad=pad, extra=extra)
    ms = [int(round(F - J)) for J in _J4]
    return [(-float(e[k]), *_radii(grid, v[:, k], ms)) for k in range(count)]


def _hole_solve(host, dot, height_nm, diameter_nm, T, F, count, *, cloud=None, strain=True, coupled=True, refine=1,
                pad=_PAD_NM, extra=_EXTRA_NM, nr=_NR, min_cells=_MIN_CELLS):
    """(energies, coefficients (component, z, radial function) per column, grid) of hole_states' states."""
    R = 0.5 * diameter_nm
    hm, dm = host_material(host), dot_material(dot, T)
    grid = _Grid(height_nm, R, _NB_HOLE, refine, pad, extra, nr, min_cells)
    V = None
    if cloud is not None and cloud[1] > 0:
        length, stored = cloud
        V = -2 * _cloud(grid, length, "s", height_nm)
        if stored == 6:
            V = V - 4 * _cloud(grid, length, "p", height_nm)
    edges = _hole_edges(grid, dm, hm, T, strain)
    A = _hole_matrix(grid, F, dm, hm, edges, V, coupled)
    floor = min(edges[0].min(), edges[1].min()) + (0.0 if V is None else V.min()) - 10.0     # below every state
    e, v = _lowest(grid, A, count, floor)
    return e, v, grid


def hole_levels(host, dot, height_nm, diameter_nm, T, *, cloud=None, refine=1) -> list:
    """[(depth [meV], F, rms radius, rms height)] of the deepest hole levels, each once per Kramers pair."""
    out = []
    for F in _HOLE_F:
        out += [(B, F, r, z) for B, r, z in
                hole_states(host, dot, height_nm, diameter_nm, T, F, cloud=cloud, refine=refine)]
    out.sort(key=lambda s: -s[0])
    return out[:_HOLE_LEVELS]


# ------------------------------------------------------------------ coupling of two stacked dots
def _ground_wave(host, dot, h, D, T, pad, field_kVcm, cloud, partner, hole=None, shift=0.0):
    """(grid, coefficients (4, nz, nb) in the radial basis, band edges, energy [meV], share of the state in and 1 nm
    around the dot) of the ground hole state F = 3/2 of a dot whose band edges are moved by `shift` [meV].
    cloud = None or (centre on this grid's z, rms radius, height, stored electrons): the electrons stored next to or in
    this dot. partner: the other dot, for its strain (_hole_edges). hole = None or (centre, rms radius, height) of one
    more hole, which repels this one."""
    hm, dm = host_material(host), dot_material(dot, T)
    grid = _Grid(h, 0.5 * D, _NB_HOLE, 1, pad, _EXTRA_NM)
    V = np.zeros((grid.r.size, grid.nz))
    if field_kVcm:                  # the hole energy rises by F z / 10; the far side is levelled off (no wall states)
        side = -math.copysign(1.0, field_kVcm)
        V = V + 0.1 * field_kVcm * side * np.minimum(side * grid.z, _DOWNHILL_NM)
    if cloud is not None:
        centre, length, height, stored = cloud
        V = V - 2 * _cloud(grid, length, "s", height, centre=centre)
        if stored == 6:
            V = V - 4 * _cloud(grid, length, "p", height, centre=centre)
    if hole is not None:
        centre, length, height = hole
        V = V + _cloud(grid, length, "s", height, centre=centre)
    inside = grid.inr[:, None] & (grid.disk > 0)[None]
    edges = tuple(np.where(inside, x + shift, x) for x in _hole_edges(grid, dm, hm, T, True, partner))
    A = _hole_matrix(grid, 1.5, dm, hm, edges, V, True)
    e, v = _lowest(grid, A, 1, min(edges[0].min(), edges[1].min()) + V.min() - 10.0)
    c = v[:, 0].reshape(4, grid.nz, grid.nb)
    near = np.abs(grid.z) < 0.5 * h + 1.0
    inr = grid.r < 0.5 * D + 1.0
    share = sum(((c[i][near] @ grid.basis(int(round(1.5 - J)))[2][:, inr]) ** 2 @ grid.w[inr]).sum()
                for i, J in enumerate(_J4))
    return grid, c, edges, float(e[0]), float(share)


@lru_cache(maxsize=1024)
def _coupling(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, barrier_nm, stored, field_kVcm, holes=2, extra_pad=0.0):
    distance = 0.5 * h_B + barrier_nm + 0.5 * h_A
    second = hole_states(host, dot_A, h_A, D_A, T, 1.5, 1)[0][1] if holes == 2 else None
    length = _electron_s(host, dot_B, h_B, D_B, T)[1] if stored else 0.0
    gb, cb, edges, E_B, share_B = _ground_wave(host, dot_B, h_B, D_B, T, _COUPLE_PAD_B_NM + extra_pad, field_kVcm,
                                 (0.0, length, h_B, stored) if stored else None,
                                 (distance, h_A, D_A, dot_material(dot_A, T)),
                                 None if second is None else (distance, second, h_A))

    def injector(shift):
        g, c, _, E, share = _ground_wave(host, dot_A, h_A, D_A, T, barrier_nm + h_B + _COUPLE_PAD_NM + extra_pad,
                                         field_kVcm, (-distance, length, h_B, stored) if stored else None,
                                         (-distance, h_B, D_B, dot_material(dot_B, T)),
                                         None if second is None else (0.0, second, h_A), shift)
        return g, c, share, E + 0.1 * field_kVcm * distance - E_B

    # the coupling counts where the two levels meet: move the edges of A until they do
    shift, (ga, ca, share_A, miss) = 0.0, injector(0.0)
    slope = 1.0
    for _ in range(8):
        if abs(miss) < _LINED_UP_MEV:
            break
        step = -miss / slope
        ga, ca, share_A, new = injector(shift + step)
        slope = min(max((new - miss) / step, 0.2), 1.5)
        shift, miss = shift + step, new
    else:
        raise ValueError("the hole levels of the two dots cannot be lined up")
    if min(share_A, share_B) < _IN_DOT:
        raise ValueError(f"the field of {field_kVcm:g} kV/cm pulls the hole out of the dot")
    inz, inr = gb.disk > 0, gb.inr
    zb = gb.z[inz] - distance                                   # the nodes of B's dot on A's z
    total = 0.0
    for i, J in enumerate(_J4):
        m = int(round(1.5 - J))
        psi_b = cb[i][inz] @ gb.basis(m)[2][:, inr]                                                 # (nz, nr)
        on_a = ca[i] @ ga.at(m, gb.r[inr])
        psi_a = np.stack([np.interp(zb, ga.z, col, left=0.0, right=0.0) for col in on_a.T], axis=1)
        well = edges[0 if i in (0, 3) else 1][np.ix_(inr, inz)].T        # heavy or light edge of B
        total += float(((psi_a * psi_b * well) @ gb.w[inr]).sum())
    return abs(total) * math.sqrt(gb.h / ga.h)


def hole_coupling(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, barrier_nm, stored, field_kVcm=0.0, holes=2) -> float:
    """Coupling [meV, positive] of the ground hole levels (F = 3/2) of dot B and of the dot A at `barrier_nm` above it
    [DR]: |<A| band-edge well of B |B>|, heavy edge for the components J = +-3/2 and light edge for J = +-1/2. Each
    state is solved in its own dot with the field of the `stored` electrons of B (0, 2 or 6: s shell of two, with six
    also a p shell of four, displaced by the centre distance for A) and in the field (kV/cm, negative: holes are pushed
    from B towards A). holes: the injector holds one or two holes before the hop; the second one stays in A and repels
    the one that hops. The edges of A are then moved until both levels meet, as in a pair that is lined up (by a few
    meV for a pair that is); with A 30 meV too deep the coupling would fall too fast with the barrier. Each state and the well carry the strain of both dots (without it the
    coupling is about half). The change of the hole masses inside B is left out of the perturbation (it would add about
    16 %). A program with both dots in one Hamiltonian gives values 1.2 to 1.3 times smaller. Calculated, not measured;
    cached."""
    if holes not in (1, 2):
        raise ValueError("holes must be 1 or 2")
    _check(h_B, D_B, T, stored)
    _check(h_A, D_A, T, stored)
    if not barrier_nm > 0.0:
        raise ValueError("barrier_nm must be above 0")
    return _coupling(host, _rounded(dot_B), round(float(h_B), 4), round(float(D_B), 4), _rounded(dot_A),
                     round(float(h_A), 4), round(float(D_A), 4), round(float(T), 2), round(float(barrier_nm), 4),
                     int(stored), round(float(field_kVcm), 4), int(holes))


def barrier_for_coupling(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, t_meV, stored, field_kVcm=0.0, holes=2):
    """(barrier [nm] at which hole_coupling is t_meV, factor by which the hop time (1 / t^2) grows for one atomic layer
    more), or None outside _BARRIER_RANGE_NM. log(t) is interpolated against the barrier between solved points; the
    result has a direct solution within 3 % of t_meV, or lies within 0.1 nm of a solved barrier."""
    if not t_meV > 0.0:
        return None

    def solve(b):
        return math.log(hole_coupling(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, b, stored, field_kVcm, holes))

    lo, hi = _BARRIER_RANGE_NM
    target = math.log(t_meV)
    points = {b: solve(b) for b in _BARRIER_PROBE_NM}
    for _ in range(8):
        x0, x1 = sorted(points, key=lambda x: abs(points[x] - target))[:2]
        slope = (points[x1] - points[x0]) / (x1 - x0)
        if not slope < 0.0:
            return None
        raw = x0 + (target - points[x0]) / slope
        b = round(min(max(raw, lo), hi), 4)
        factor = math.exp(-2.0 * slope * _MONOLAYER_NM)
        if abs(b - raw) < 1e-4:                                             # inside the range
            if min(abs(x - b) for x in points) <= 0.1:
                return b, factor
        elif b in points and (points[b] - target) * (raw - b) < 0.0:       # beyond the end of the range
            return None
        points[b] = solve(b)
        if abs(math.expm1(points[b] - target)) < 0.03:
            return b, factor
    return None


# ------------------------------------------------------------------ Coulomb energies of the solved states
@dataclass(frozen=True)
class ShellFactors:
    """Shell means of the Coulomb energies over U_ee (electron pairs) and U_eh (hole with electron) [DR]. The defaults
    are the values of equal oscillator orbitals. Means over spin and shell: s-p = direct - exchange / 2 and the same
    for s-d; pp, pd, dd hold their exchange already."""
    sp_direct: float = 3 / 4
    sp_exchange: float = 1 / 4
    pp: float = 5 / 8
    sd_direct: float = 19 / 32
    sd_exchange: float = 3 / 32
    pd: float = 77 / 128 - 23 / 256
    dd: float = 0.5712890625 - 0.1025390625 / 3
    hole_p: float = 3 / 4           # attraction of the s hole by a p electron over U_eh
    hole_d: float = 19 / 32         # the same by a d electron

    @property
    def sp(self) -> float:
        return self.sp_direct - self.sp_exchange / 2

    @property
    def sd(self) -> float:
        return self.sd_direct - self.sd_exchange / 2


_OSCILLATOR = ShellFactors()


def _q_nodes(nq=_NQ, qmax=_QMAX):
    x, w = np.polynomial.legendre.leggauss(nq)
    return 0.5 * qmax * (x + 1), 0.5 * qmax * w


def _form(q, r, wrho, M=0):
    """F(q, z), shape (nq, nz): wrho (nr, nz) = density (or transition density) times the radial weights r dr."""
    return jv(M, np.outer(q, r)) @ wrho


def _kernel(q, z_a, h_a, z_b, h_b, distance=0.0):
    """exp(-q |z - z' - distance|) averaged over the z cell of z (width h_a) and of z' (width h_b), (nq, na, nb). Exact
    for a density that is constant in each cell, through the second antiderivative of the exponential [DR]."""
    x = z_a[:, None] - z_b[None, :] - distance
    q = q[:, None, None]

    def second(u):
        a = q * np.abs(u)
        return (np.expm1(-a) + a) / q**2

    p, m = 0.5 * (h_a + h_b), 0.5 * (h_a - h_b)
    return (second(x + p) - second(x + m) - second(x - m) + second(x - p)) / (h_a * h_b)


def _coulomb_energy(wq, F_a, F_b, kernel) -> float:
    """C integral dq sum_zz' F_a(q,z) F_b(q,z') kernel(q,z,z') [meV]."""
    return _COULOMB * float(np.sum(wq[:, None] * F_a * np.einsum("qij,qj->qi", kernel, F_b)))


def _coulomb_cells(h) -> int:
    """Least number of z cells of a wave function that goes into a Coulomb energy. A dot that has that many anyway
    shares its solved states with the level calculation (the same cache key)."""
    return _MIN_CELLS if (int(round(h / _CELL_NM)) | 1) >= _COULOMB_MIN_CELLS else _COULOMB_MIN_CELLS


@lru_cache(maxsize=1024)
def _electron_wave(host, dot, h, D, T, m=0, refine=1, nr=_NR, min_cells=_MIN_CELLS):
    """(depth, rms in-plane radius, rms height, grid, f (nr, nz)) of the lowest electron level of angular number m; f is
    the radial wave function with sum of w f^2 = 1."""
    depth, grid, v = _electron_solve(host, dot, h, D, T, m, refine=refine, nr=nr, min_cells=min_cells)
    f = (v.reshape(grid.nz, grid.nb) @ grid.basis(m)[2]).T
    f = f / math.sqrt(float(grid.w @ (f**2).sum(axis=1)))
    return (depth, *_radii(grid, v, [m]), grid, f)


@lru_cache(maxsize=1024)
def _hole_wave(host, dot, h, D, T, refine=1, nr=_NR, min_cells=_MIN_CELLS):
    """(depth, rms radius, rms height, grid, density (nr, nz)) of the deepest hole level without electrons; F = 1/2 and
    3/2 are the candidates. The density is the sum over the four components, normalised to 1 with the part outside."""
    found = []
    for F in (0.5, 1.5):
        e, v, grid = _hole_solve(host, dot, h, D, T, F, 1, refine=refine, nr=nr, min_cells=min_cells)
        ms = [int(round(F - J)) for J in _J4]
        found.append(((-float(e[0]), *_radii(grid, v[:, 0], ms)), grid, v[:, 0], ms))
    level, grid, v, ms = max(found, key=lambda s: s[0])
    c = v.reshape(4, grid.nz, grid.nb)
    rho = sum((c[i] @ grid.basis(m)[2]) ** 2 for i, m in enumerate(ms)).T
    return (*level, grid, rho / float(grid.w @ rho.sum(axis=1)))


@lru_cache(maxsize=1024)
def _coulomb_set(host, dot, h, D, T, shells=2, refine=1, nr=_NR, nq=_NQ, qmax=_QMAX):
    """(U_ee, U_eh, U_hh, ShellFactors) of one dot. shells = highest electron shell whose factors are calculated (0 s,
    1 p, 2 d); the others, and shells that are not bound, keep the oscillator value."""
    q, wq = _q_nodes(nq, qmax)
    cells = _coulomb_cells(h)
    s = _electron_wave(host, dot, h, D, T, 0, refine, nr, cells)
    hole = _hole_wave(host, dot, h, D, T, refine, nr, cells)
    grid = s[3]                                 # electrons and holes of one dot share the nodes in r and z
    kernel = _kernel(q, grid.z, grid.h, grid.z, grid.h)
    w = grid.w[:, None]

    def U(a, b):
        return _coulomb_energy(wq, a, b, kernel)

    def density(wave):
        return _form(q, grid.r, w * wave[4] ** 2)

    def exchange(a, b, M):
        F = _form(q, grid.r, w * a[4] * b[4], M)
        return U(F, F)

    F_h = _form(q, grid.r, w * hole[4])
    F_s = density(s)
    U_ee, U_eh, U_hh = U(F_s, F_s), U(F_s, F_h), U(F_h, F_h)
    found = {}
    p = _electron_wave(host, dot, h, D, T, 1, refine, nr, cells) if shells >= 1 and s[0] > 0.0 else None
    if p is not None and p[0] > 0.0:
        F_p = density(p)
        found.update(sp_direct=U(F_s, F_p) / U_ee, sp_exchange=exchange(s, p, 1) / U_ee,
                     pp=(U(F_p, F_p) - exchange(p, p, 2) / 3) / U_ee, hole_p=U(F_p, F_h) / U_eh)
    d = _electron_wave(host, dot, h, D, T, 2, refine, nr, cells) if shells >= 2 and s[0] > 0.0 else None
    if d is not None and d[0] > 0.0:
        F_d = density(d)
        found.update(sd_direct=U(F_s, F_d) / U_ee, sd_exchange=exchange(s, d, 2) / U_ee,
                     dd=(U(F_d, F_d) - exchange(d, d, 4) / 3) / U_ee, hole_d=U(F_d, F_h) / U_eh)
        if "pp" in found:
            found["pd"] = (U(F_p, F_d) - (exchange(p, d, 1) + exchange(p, d, 3)) / 4) / U_ee
    return U_ee, U_eh, U_hh, ShellFactors(**found)


@lru_cache(maxsize=1024)
def _pair(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, distance_nm, refine=1, nr=_NR, nq=_NQ, qmax=_QMAX):
    q, wq = _q_nodes(nq, qmax)
    a = _hole_wave(host, dot_A, h_A, D_A, T, refine, nr, _coulomb_cells(h_A))
    b = _hole_wave(host, dot_B, h_B, D_B, T, refine, nr, _coulomb_cells(h_B))
    g_A, g_B = a[3], b[3]
    kernel = _kernel(q, g_B.z, g_B.h, g_A.z, g_A.h, distance_nm)      # A's centre lies distance_nm above B's
    F_A = _form(q, g_A.r, g_A.w[:, None] * a[4])
    on_B = [_form(q, g_B.r, g_B.w[:, None] * b[4])]
    for m in (0, 1, 2):
        e = _electron_wave(host, dot_B, h_B, D_B, T, m, refine, nr, _coulomb_cells(h_B))
        on_B.append(_form(q, e[3].r, e[3].w[:, None] * e[4] ** 2))
    return tuple(_coulomb_energy(wq, F, F_A, kernel) for F in on_B)


def pair_energies(host, dot_B, h_B, D_B, dot_A, h_A, D_A, T, distance_nm) -> tuple:
    """(V_hh, V_s, V_p, V_d) [meV] between the hole ground state of dot A and, in dot B at the centre distance
    distance_nm below it, the hole ground state and the s, p (m = 1) and d (m = 2) electrons [DR]. Each state is solved
    in its own dot without the other charges. Cached on rounded inputs."""
    _check(h_B, D_B, T, 0)
    _check(h_A, D_A, T, 0)
    if not distance_nm >= 0.0:
        raise ValueError("distance_nm must not be negative")
    return _pair(host, _rounded(dot_B), round(float(h_B), 4), round(float(D_B), 4), _rounded(dot_A),
                 round(float(h_A), 4), round(float(D_A), 4), round(float(T), 2), round(float(distance_nm), 4))


# ------------------------------------------------------------------ the dot
@dataclass(frozen=True)
class DiskDot:
    """Levels and line of one disk dot; all energies meV, lengths nm."""
    host: str
    stored: int
    height_nm: float
    diameter_nm: float
    B_e_meV: float                  # electron s level below the host's conduction edge (0 = not bound)
    B_h_meV: float                  # deepest hole level above the host's valence edge, without electrons
    D_e_meV: float | None           # electron s to p; None = no bound p level
    D_e2_meV: float | None          # electron p to d; None = no bound d level
    D_2s_meV: float | None          # electron p to the second s level; None = not bound
    hole_levels_meV: tuple          # ((gap above the ground level, F), ...), with the stored electrons, ground first
    U_ee_meV: float
    U_eh_meV: float
    U_hh_meV: float
    r_e_nm: float                   # rms in-plane radius, electron s
    r_h_nm: float                   # rms in-plane radius, hole ground level
    z_e_nm: float
    z_h_nm: float
    line_nm: float
    E_X_meV: float                  # photon energy with the stored electrons
    factors: ShellFactors           # shell means relative to U_ee and U_eh

    @property
    def D_h_meV(self) -> float | None:
        return self.hole_levels_meV[1][0] if len(self.hole_levels_meV) > 1 else None

    @property
    def D_h2_meV(self) -> float | None:
        """First to third excited level: the first d-like level above the p-like pair."""
        lv = self.hole_levels_meV
        return lv[3][0] - lv[1][0] if len(lv) > 3 else None

    @property
    def D_h_same_F_meV(self) -> float | None:
        """Gap to the first excited level with the F of the ground level: the level a hop can reach."""
        ground = self.hole_levels_meV[0][1]
        return next((gap for gap, F in self.hole_levels_meV[1:] if F == ground), None)

    @property
    def l_xy_nm(self) -> float:
        """Gaussian sizes for the phonon form factor, mapped as in dot_levels.levels."""
        return math.sqrt(0.5 * (self.r_e_nm**2 + self.r_h_nm**2))

    @property
    def l_z_nm(self) -> float:
        return math.sqrt(2.0) * math.sqrt(0.5 * (self.z_e_nm**2 + self.z_h_nm**2))


def electron_pair_energy(N: int, factors: ShellFactors = _OSCILLATOR) -> float:
    """Electron-electron energy of N electrons in units of U_ee, s filled first, then p."""
    ns, np_ = min(N, 2), max(N - 2, 0)
    return ns * (ns - 1) / 2 + factors.sp * ns * np_ + factors.pp * np_ * (np_ - 1) / 2


def photon_energy(E_gap, B_e, B_h, U_ee, U_eh, stored, factors: ShellFactors = _OSCILLATOR) -> float:
    """Photon energy (formula of the module docstring): an s electron and the s hole recombine."""
    N = max(int(stored), 1)
    ns, np_ = min(N, 2), max(N - 2, 0)
    ee = U_ee * ((ns - 1) + factors.sp * np_)             # E_ee(N) - E_ee(N - 1), an s electron removed
    return E_gap - B_e - B_h + ee - (ns + factors.hole_p * np_) * U_eh


def _rounded(dot):
    return dot if isinstance(dot, str) else (dot[0], *(None if x is None else round(float(x), 5) for x in dot[1:]))


def _check(height_nm, diameter_nm, T, stored):
    if not (height_nm > 0.0 and diameter_nm > 0.0 and T > 0.0):
        raise ValueError("the dot needs height, diameter and temperature above 0")
    if stored not in _STORED:
        raise ValueError(f"stored must be one of {_STORED}, got {stored}")


def _electron_s(host, dot, h, D, T):
    return _electron_wave(host, dot, h, D, T, 0, 1, _NR, _MIN_CELLS)[:3]


def _ground_hole(host, dot, h, D, T):
    """(depth, rms radius, rms height) of the deepest hole level without electrons."""
    return _hole_wave(host, dot, h, D, T, 1, _NR, _MIN_CELLS)[:3]


def _line(host, dot, h, D, T, stored):
    """(photon energy, B_e, electron radii, hole (depth, radii), U_ee, U_eh, U_hh)."""
    B_e, r_e, z_e = _electron_s(host, dot, h, D, T)
    B_h, r_h, z_h = _ground_hole(host, dot, h, D, T)
    U_ee, U_eh, U_hh, factors = _coulomb_set(host, dot, h, D, T, 1 if stored == 6 else 0)    # the line needs no d shell
    E_gap = 1e3 * M.bandgap(host_material(host), T)
    E = photon_energy(E_gap, max(B_e, 0.0), B_h, U_ee, U_eh, stored, factors)
    return E, max(B_e, 0.0), r_e, z_e, B_h, r_h, z_h, U_ee, U_eh, U_hh


@lru_cache(maxsize=1024)
def _disk_dot(host, dot, h, D, T, stored) -> DiskDot:
    E, B_e, r_e, z_e, B_h, r_h, z_h, U_ee, U_eh, U_hh = _line(host, dot, h, D, T, stored)
    if not B_h > 0.0:
        raise ValueError("the dot does not bind a hole")

    p, d = (_electron_wave(host, dot, h, D, T, m, 1, _NR, _MIN_CELLS)[0] for m in (1, 2))
    s2 = electron_level(host, dot, h, D, T, 0, 1)[0]
    D_e = B_e - p if p > 0.0 and B_e > 0.0 else None
    holes = [s for s in hole_levels(host, dot, h, D, T, cloud=(r_e, stored) if stored else None) if s[0] > 0.0]
    if not holes:
        raise ValueError("the dot does not bind a hole next to its stored electrons")
    levels = tuple((holes[0][0] - s[0], s[1]) for s in holes)
    return DiskDot(host=host, stored=stored, height_nm=h, diameter_nm=D, B_e_meV=B_e, B_h_meV=B_h, D_e_meV=D_e,
                   D_e2_meV=p - d if D_e is not None and d > 0.0 else None,
                   D_2s_meV=p - s2 if D_e is not None and s2 > 0.0 else None, hole_levels_meV=levels,
                   U_ee_meV=U_ee, U_eh_meV=U_eh, U_hh_meV=U_hh, r_e_nm=r_e, r_h_nm=r_h, z_e_nm=z_e, z_h_nm=z_h,
                   line_nm=HC_MEV_NM / E, E_X_meV=E, factors=_coulomb_set(host, dot, h, D, T, 2)[3])


def disk_dot(host: str, dot, height_nm: float, diameter_nm: float, T: float, stored: int = 0) -> DiskDot:
    """Levels and line of a disk dot with `stored` electrons (0, 2 or 6). Cached on rounded inputs."""
    _check(height_nm, diameter_nm, T, stored)
    return _disk_dot(host, _rounded(dot), round(float(height_nm), 4), round(float(diameter_nm), 4),
                     round(float(T), 2), int(stored))


@lru_cache(maxsize=1024)
def _design(host, dot, D, T, target_nm, stored) -> float:
    def miss(h):
        return HC_MEV_NM / _line(host, dot, round(h, 4), D, T, stored)[0] - target_nm

    lo, hi = DESIGN_HEIGHT_RANGE_NM
    f_lo, f_hi = miss(lo), miss(hi)
    if f_lo > 0.0 or f_hi < 0.0:
        raise ValueError(f"no design: base {D:g} nm at {T:g} K cannot emit at {target_nm:g} nm (height {lo:g} to "
                         f"{hi:g} nm covers {f_lo + target_nm:.0f} to {f_hi + target_nm:.0f} nm)")
    return float(brentq(miss, lo, hi, xtol=2e-3))


def design_height(host: str, dot, D: float, T: float, target_nm: float, stored: int = 0) -> float:
    """Height [nm] at which the disk of diameter D emits at target_nm with `stored` electrons."""
    _check(1.0, D, T, stored)
    if not target_nm > 0.0:
        raise ValueError("target_nm must be above 0")
    return _design(host, _rounded(dot), round(float(D), 4), round(float(T), 2), float(target_nm), int(stored))


@lru_cache(maxsize=1024)
def _design_arsenic(host, x_ga, h, D, T, target_nm, stored) -> float:
    def miss(y):
        return HC_MEV_NM / _line(host, ("InGaAsP", x_ga, round(y, 5)), h, D, T, stored)[0] - target_nm

    lo, hi = COMPOSITION_Y_RANGE
    f_lo, f_hi = miss(lo), miss(hi)
    if f_lo > 0.0 or f_hi < 0.0:
        raise ValueError(f"no design: InGaAsP disk {h:g} x {D:g} nm cannot emit at {target_nm:g} nm (arsenic {lo:g} "
                         f"to {hi:g} covers {f_lo + target_nm:.0f} to {f_hi + target_nm:.0f} nm)")
    return float(brentq(miss, lo, hi, xtol=2e-5))


def design_arsenic(host: str, x_ga: float, height_nm: float, D: float, T: float, target_nm: float,
                   stored: int = 0) -> float:
    """Arsenic content of an InGaAsP disk of the given size that emits at target_nm with `stored` electrons."""
    _check(height_nm, D, T, stored)
    if not target_nm > 0.0:
        raise ValueError("target_nm must be above 0")
    return _design_arsenic(host, round(float(x_ga), 5), round(float(height_nm), 4), round(float(D), 4),
                           round(float(T), 2), float(target_nm), int(stored))


def line_drift_meV_per_K(host: str, dot, height_nm: float, diameter_nm: float, T: float, stored: int = 0) -> float:
    """How far the line of the dot falls per kelvin [meV/K]: the levels solved at T and 2 K higher [DR]. Calculated,
    not measured."""
    return 0.5 * (disk_dot(host, dot, height_nm, diameter_nm, T, stored).E_X_meV
                  - disk_dot(host, dot, height_nm, diameter_nm, T + 2.0, stored).E_X_meV)
