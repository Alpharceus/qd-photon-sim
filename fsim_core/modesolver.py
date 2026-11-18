"""Semi-vectorial finite-difference eigenmode solver for a 2D waveguide cross-section.

Method: Stern, IEE Proc. J 135, 56 (1988) [DR], with a diagonal permittivity (eps_xx, eps_yy, eps_zz) so that x-cut /
z-cut LiNbO3 is covered (physics brief .workers/wg/physics-brief.md 3.2). Axes: x lateral, y vertical, z propagation.

  quasi-TE (E_x dominant):  d/dx[(1/eps_zz) d/dx(eps_xx E_x)] + d2/dy2 E_x + k0^2 eps_xx E_x = beta^2 E_x
  quasi-TM (E_y dominant):  d2/dx2 E_y + d/dy[(1/eps_zz) d/dy(eps_yy E_y)] + k0^2 eps_yy E_y = beta^2 E_y

The cross-section is a list of rectangles (material, x0, x1, y0, y1) in nm painted in order over a background cladding;
each grid cell takes the area-weighted average of eps over its footprint ("index averaging at interfaces") [A]. Unknowns
sit at cell centres of a uniform grid; the window edges are Dirichlet (field 0), so the window must hold the evanescent
tails (the callers use margins >= ~1 wavelength). Eigenpairs come from scipy.sparse.linalg.eigs in shift-invert mode,
shift just above k0^2 max(eps) so the guided modes (largest beta^2) converge first; the starting vector is fixed, so a
solve is deterministic.

Longitudinal field (brief 3.2 item 1): recovered from Gauss's law, e_z = i/(beta eps_zz) d/dx(eps_xx e_x) for quasi-TE
(d/dy(eps_yy e_y) for quasi-TM), and included in the energy integral int eps|e|^2 dA. The minor transverse component
(e_y of a quasi-TE mode) is neglected: that is the semi-vectorial approximation [A]. Mode hybridisation (TE-TM crossings)
is invisible to this solver (brief pitfall 8.7); callers compare TE and TM n_eff to warn.

Only numpy and scipy are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs

from . import chip_materials

DEFAULT_RES_FRACTION = 60.0       # [A] default grid step = lambda / 60 (15.5 nm at 930 nm; brief 3.2 suggests 10-20 nm)
MAX_UNKNOWNS = 300_000            # [A] grid cap: shift-invert LU of a 5-point operator stays ~< 1 GB and ~< 30 s on 2 threads


class GridTooLargeError(ValueError):
    """The requested grid exceeds MAX_UNKNOWNS: an input error (grid step too fine for the window), not a geometry that
    fails to guide."""


@dataclass(frozen=True)
class Rect:
    """A rectangle of `material` (chip_materials.eps_tensor token or a numeric index), coordinates in nm."""
    material: object
    x0: float
    x1: float
    y0: float
    y1: float
    name: str = ""


@dataclass(frozen=True)
class CrossSection:
    rects: tuple
    background: object = "SiO2"
    window: tuple = (-1000.0, 1000.0, -1000.0, 1000.0)       # (x0, x1, y0, y1) nm


@dataclass
class Grid:
    x: np.ndarray                   # cell centres, nm
    y: np.ndarray
    dx: float
    dy: float
    exx: np.ndarray                 # (Nx, Ny)
    eyy: np.ndarray
    ezz: np.ndarray
    masks: dict                     # rect name -> area-fraction array (Nx, Ny), for confinement integrals


@dataclass
class Mode:
    n_eff: float
    beta: float                     # 1/nm
    pol: str
    lambda_nm: float
    grid: Grid
    e_t: np.ndarray                 # dominant transverse field (Nx, Ny), real, max |e_t| = +1
    e_z: np.ndarray                 # |e_z| (the physical e_z is i x this, in quadrature)
    parity: float = float("nan")    # int e(x) e(-x) / int e^2 (+1 even, -1 odd); NaN if the window is not x-symmetric
    notes: list = field(default_factory=list)

    # ---------- integrals
    def _eps_t(self):
        return self.grid.exx if self.pol == "TE" else self.grid.eyy

    def energy(self):
        """int eps_r |e|^2 dA (nm^2) with the transverse and the recovered longitudinal field."""
        g = self.grid
        return float(np.sum(self._eps_t() * self.e_t ** 2 + g.ezz * self.e_z ** 2) * g.dx * g.dy)

    def energy_in(self, mask):
        g = self.grid
        return float(np.sum(mask * (self._eps_t() * self.e_t ** 2 + g.ezz * self.e_z ** 2)) * g.dx * g.dy)

    def energy_fraction(self, name):
        """Energy fraction int_rect eps|e|^2 / int eps|e|^2 in the named rectangle(s) (names may repeat)."""
        m = self.grid.masks.get(name)
        if m is None:
            return 0.0
        return self.energy_in(m) / self.energy()

    def field_fraction(self, name, component="all"):
        """Plain field fraction int_rect |e|^2 / int_window |e|^2 (no eps weight) in the named rectangle(s): Churaev et
        al., Nat. Commun. 14, 3499 (2023)'s 'mode participation factor' Gamma = int_LN |E|^2 dS / int |E|^2 dS [V]
        (physics check finding 5). component: 'all' (|e_t|^2 + |e_z|^2) or 't' (dominant transverse in the numerator
        only; the denominator always holds every component)."""
        m = self.grid.masks.get(name)
        if m is None:
            return 0.0
        tot = self.e_t ** 2 + self.e_z ** 2
        num = self.e_t ** 2 if component == "t" else tot
        return float(np.sum(m * num) / np.sum(tot))

    def energy_in_t(self, mask):
        """int_mask eps_t |e_t|^2 dA: the dominant transverse component only (the LN c-axis component for x-cut TE /
        z-cut TM; physics check finding 5)."""
        g = self.grid
        return float(np.sum(mask * self._eps_t() * self.e_t ** 2) * g.dx * g.dy)

    def field_at(self, x_nm, y_nm):
        """(e_t, e_z, eps_t) bilinearly interpolated at a point (e_z is the magnitude of the quadrature component)."""
        g = self.grid

        def interp(a):
            ix = np.interp(x_nm, g.x, np.arange(g.x.size))
            iy = np.interp(y_nm, g.y, np.arange(g.y.size))
            i0, j0 = int(np.floor(ix)), int(np.floor(iy))
            i1, j1 = min(i0 + 1, g.x.size - 1), min(j0 + 1, g.y.size - 1)
            fx, fy = ix - i0, iy - j0
            return float((1 - fx) * (1 - fy) * a[i0, j0] + fx * (1 - fy) * a[i1, j0]
                         + (1 - fx) * fy * a[i0, j1] + fx * fy * a[i1, j1])
        return interp(self.e_t), interp(self.e_z), interp(self._eps_t())

    def A_eff_um2(self, x_nm, y_nm, dipole=(1.0, 0.0, 0.0), eps_dot=None):
        """Energy-normalised area at the point for the real dipole unit vector (px, py, pz) [DR] (brief 2.2):
        A_eff = int eps_r|e|^2 dA / (eps_r(rho_d) |p.e(rho_d)|^2), in um^2. e = (e_x, 0, i e_z) for quasi-TE
        ((0, e_y, i e_z) for quasi-TM), so |p.e|^2 = p_t^2 e_t^2 + p_z^2 e_z^2. eps_dot overrides the local eps
        (default: the grid eps at the point)."""
        p = np.asarray(dipole, dtype=float)
        p = p / np.linalg.norm(p)
        et, ez, eps_loc = self.field_at(x_nm, y_nm)
        pt = p[0] if self.pol == "TE" else p[1]
        proj = pt * pt * et * et + p[2] * p[2] * ez * ez
        if proj <= 0:
            return float("inf")
        eps_d = eps_loc if eps_dot is None else float(eps_dot)
        return self.energy() / (eps_d * proj) * 1e-6

    def overlap(self, other):
        """Normalised scalar overlap |int e1 e2|^2 / (int e1^2 int e2^2) of the dominant transverse fields (same grid) [A]."""
        a, b = self.e_t, other.e_t
        if a.shape != b.shape:
            raise ValueError("overlap needs both modes on the same grid")
        return float(np.sum(a * b) ** 2 / (np.sum(a * a) * np.sum(b * b)))


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
def _axis(lo, hi, step):
    n = max(int(round((hi - lo) / step)), 8)
    d = (hi - lo) / n
    return lo + d * (np.arange(n) + 0.5), d


def _cover(centres, d, a0, a1):
    """Fraction of each cell [c - d/2, c + d/2] covered by [a0, a1]."""
    lo = np.maximum(centres - d / 2, a0)
    hi = np.minimum(centres + d / 2, a1)
    return np.clip(hi - lo, 0.0, None) / d


def _steps(lambda_nm, res_nm):
    if isinstance(res_nm, (tuple, list)):
        return float(res_nm[0]), float(res_nm[1])
    r = float(res_nm) if res_nm else float(lambda_nm) / DEFAULT_RES_FRACTION
    return r, r


def grid_size(section: CrossSection, lambda_nm, res_nm=None):
    """(Nx, Ny) of the grid build_grid would make (no allocation)."""
    rx, ry = _steps(lambda_nm, res_nm)
    if not (rx > 0 and ry > 0):
        raise ValueError(f"grid step must be > 0, got {res_nm!r}")
    X0, X1, Y0, Y1 = section.window
    return max(int(round((X1 - X0) / rx)), 8), max(int(round((Y1 - Y0) / ry)), 8)


def build_grid(section: CrossSection, lambda_nm, res_nm=None, mat_lambda_nm=None):
    """Uniform cell-centred grid of the section with area-averaged diagonal eps. res_nm: one step for both axes, a
    (dx, dy) pair, or None for lambda / DEFAULT_RES_FRACTION. mat_lambda_nm: wavelength at which the material
    permittivities are evaluated (default lambda_nm); a fixed value freezes material dispersion (frozen-index n_g,
    hybrid_wg._ng)."""
    lam_mat = float(mat_lambda_nm) if mat_lambda_nm else float(lambda_nm)
    rx, ry = _steps(lambda_nm, res_nm)
    X0, X1, Y0, Y1 = section.window
    x, dx = _axis(X0, X1, rx)
    y, dy = _axis(Y0, Y1, ry)
    eb = chip_materials.eps_tensor(section.background, lam_mat)
    E = [np.full((x.size, y.size), eb[k]) for k in range(3)]
    masks = {}
    for r in section.rects:
        f = np.outer(_cover(x, dx, r.x0, r.x1), _cover(y, dy, r.y0, r.y1))
        if not f.any():
            continue
        er = chip_materials.eps_tensor(r.material, lam_mat)
        for k in range(3):
            E[k] = E[k] * (1 - f) + er[k] * f
        if r.name:
            for nm, m in list(masks.items()):         # a later rectangle overwrites earlier ones
                masks[nm] = m * (1 - f)
            masks[r.name] = masks.get(r.name, np.zeros_like(f)) + f
    return Grid(x, y, dx, dy, E[0], E[1], E[2], masks)


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------
def _operator(g: Grid, k0, pol):
    Nx, Ny = g.x.size, g.y.size
    N = Nx * Ny
    idx = np.arange(N).reshape(Nx, Ny)
    if pol == "TE":
        e_t, e_n = g.exx, g.ezz          # derivative with the interface weighting along x
        along_x = True
    else:
        e_t, e_n = g.eyy, g.ezz
        along_x = False
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(v.ravel())

    diag = k0 * k0 * e_t
    # weighted direction: d/du[(1/e_n) d/du(e_t E)]
    d = g.dx if along_x else g.dy
    if along_x:
        en_p = np.empty_like(e_n); en_p[:-1] = 0.5 * (e_n[:-1] + e_n[1:]); en_p[-1] = e_n[-1]
        en_m = np.empty_like(e_n); en_m[1:] = 0.5 * (e_n[1:] + e_n[:-1]); en_m[0] = e_n[0]
        diag = diag - e_t * (1 / en_p + 1 / en_m) / d ** 2
        add(idx[:-1, :], idx[1:, :], e_t[1:, :] / en_p[:-1, :] / d ** 2)
        add(idx[1:, :], idx[:-1, :], e_t[:-1, :] / en_m[1:, :] / d ** 2)
        # plain Laplacian along y
        diag = diag - 2.0 / g.dy ** 2
        add(idx[:, :-1], idx[:, 1:], np.full((Nx, Ny - 1), 1.0 / g.dy ** 2))
        add(idx[:, 1:], idx[:, :-1], np.full((Nx, Ny - 1), 1.0 / g.dy ** 2))
    else:
        en_p = np.empty_like(e_n); en_p[:, :-1] = 0.5 * (e_n[:, :-1] + e_n[:, 1:]); en_p[:, -1] = e_n[:, -1]
        en_m = np.empty_like(e_n); en_m[:, 1:] = 0.5 * (e_n[:, 1:] + e_n[:, :-1]); en_m[:, 0] = e_n[:, 0]
        diag = diag - e_t * (1 / en_p + 1 / en_m) / d ** 2
        add(idx[:, :-1], idx[:, 1:], e_t[:, 1:] / en_p[:, :-1] / d ** 2)
        add(idx[:, 1:], idx[:, :-1], e_t[:, :-1] / en_m[:, 1:] / d ** 2)
        diag = diag - 2.0 / g.dx ** 2
        add(idx[:-1, :], idx[1:, :], np.full((Nx - 1, Ny), 1.0 / g.dx ** 2))
        add(idx[1:, :], idx[:-1, :], np.full((Nx - 1, Ny), 1.0 / g.dx ** 2))
    add(idx, idx, diag)
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return A


def _ez(g: Grid, e, beta, pol):
    """|e_z| = |d/du(eps_t e)| / (beta eps_zz) by central differences (Gauss's law, brief 3.2 item 1)."""
    if pol == "TE":
        D = g.exx * e
        dD = np.gradient(D, g.dx, axis=0)
    else:
        D = g.eyy * e
        dD = np.gradient(D, g.dy, axis=1)
    return np.abs(dD) / (beta * g.ezz)


def _column_slab_neff(g: Grid, col, k0, pol):
    """n_eff of the highest bound 1D mode of one boundary column (x fixed, profile along y), same discretisation."""
    e_t = (g.exx if pol == "TE" else g.eyy)[col, :]
    e_n = g.ezz[col, :]
    Ny = e_t.size
    if pol == "TE":
        A = (np.diag(np.full(Ny - 1, 1.0), 1) + np.diag(np.full(Ny - 1, 1.0), -1) - 2 * np.eye(Ny)) / g.dy ** 2
    else:
        en_p = np.r_[0.5 * (e_n[:-1] + e_n[1:]), e_n[-1]]
        en_m = np.r_[e_n[0], 0.5 * (e_n[1:] + e_n[:-1])]
        A = (np.diag(-e_t * (1 / en_p + 1 / en_m)) + np.diag(e_t[1:] / en_p[:-1], 1)
             + np.diag(e_t[:-1] / en_m[1:], -1)) / g.dy ** 2
    A = A + np.diag(k0 * k0 * e_t)
    b2 = np.linalg.eigvals(A).real.max()
    return float(np.sqrt(b2) / k0) if b2 > 0 else 0.0


def cladding_indices(g: Grid, pol="TE", k0=None):
    """(n_rows, n_cols): the guidance thresholds of the top / bottom boundary rows (vertical decay) and of the left / right
    boundary columns (lateral decay; their 1D slab-mode n_eff when k0 is given, else their largest material index).
    cladding_index is the larger of the two."""
    e = g.exx if pol == "TE" else g.eyy
    n_rows = float(np.sqrt(np.concatenate([e[:, 0], e[:, -1]]).max()))
    if k0 is None:
        return n_rows, float(np.sqrt(np.concatenate([e[0, :], e[-1, :]]).max()))
    return n_rows, max(_column_slab_neff(g, 0, k0, pol), _column_slab_neff(g, -1, k0, pol))


def cladding_index(g: Grid, pol="TE", k0=None):
    """Guidance threshold of the window: the largest index of the top / bottom boundary rows (semi-infinite claddings)
    and, when k0 is given, the n_eff of the 1D slab mode of the left / right boundary columns (a film that runs out of
    the window laterally, e.g. an unetched LN slab, is a lateral cladding whose threshold is its slab-mode index, not its
    material index). Without k0 the lateral columns count by their largest material index."""
    e = g.exx if pol == "TE" else g.eyy
    rows = np.concatenate([e[:, 0], e[:, -1]])
    n_rows = float(np.sqrt(rows.max()))
    if k0 is None:
        cols = np.concatenate([e[0, :], e[-1, :]])
        return max(n_rows, float(np.sqrt(cols.max())))
    return max(n_rows, _column_slab_neff(g, 0, k0, pol), _column_slab_neff(g, -1, k0, pol))


def solve(section: CrossSection, lambda_nm, pol="TE", n_modes=4, res_nm=None, n_clad=None, mat_lambda_nm=None):
    """Guided modes of the cross-section, highest n_eff first.

    Returns (modes, info): modes = list[Mode] of the guided modes found (n_eff above the boundary-ring cladding index,
    at most n_modes); info = {'n_clad', 'n_clad_rows', 'n_clad_cols', 'mode_count', 'mode_count_capped', 'grid'}. n_clad overrides the guidance
    threshold (e.g. a slab that spans the whole window, whose own index is on the boundary ring). mat_lambda_nm: see
    build_grid (materials frozen at that wavelength). info also holds 'n_clad_rows' / 'n_clad_cols' (cladding_indices),
    from which a caller sizes the window margin.
    Raises GridTooLargeError (a ValueError) above MAX_UNKNOWNS unknowns, and ValueError when ARPACK fails."""
    pol = str(pol).upper()
    if pol not in ("TE", "TM"):
        raise ValueError("pol must be TE or TM")
    nx, ny = grid_size(section, lambda_nm, res_nm)
    if nx * ny > MAX_UNKNOWNS:
        raise GridTooLargeError(f"mode-solver grid of {nx} x {ny} = {nx * ny} unknowns exceeds the cap of {MAX_UNKNOWNS}: "
                                f"use a coarser grid step (res_nm {res_nm!r}) or a smaller cross-section")
    g = build_grid(section, lambda_nm, res_nm, mat_lambda_nm)
    k0 = 2 * pi / float(lambda_nm)
    A = _operator(g, k0, pol)
    e_t = g.exx if pol == "TE" else g.eyy
    sigma = k0 * k0 * float(e_t.max()) * 1.0001
    k = int(min(max(n_modes, 1) + 2, A.shape[0] - 2))
    v0 = np.random.default_rng(12345).standard_normal(A.shape[0])     # fixed start: deterministic, both parities
    try:
        w, V = eigs(A, k=k, sigma=sigma, which="LM", v0=v0, tol=1e-12, maxiter=20000)
    except (ArpackNoConvergence, ArpackError) as err:
        raise ValueError(f"the {pol} eigen-solve did not converge at {float(lambda_nm):g} nm "
                         f"({type(err).__name__}: {err})") from err
    order = np.argsort(-w.real)
    n_rows, n_cols = cladding_indices(g, pol, k0)
    n_clad = max(n_rows, n_cols) if n_clad is None else float(n_clad)
    Nx, Ny = g.x.size, g.y.size
    sym = abs(g.x[0] + g.x[-1]) < 1e-6 * max(1.0, abs(g.x[0]))
    modes = []
    for j in order:
        b2 = float(w[j].real)
        if b2 <= 0:
            continue
        neff = np.sqrt(b2) / k0
        if neff <= n_clad * (1 + 1e-9):
            continue
        f = V[:, j]
        f = f.real if np.abs(f.real).max() >= np.abs(f.imag).max() else f.imag
        f = np.asarray(f, dtype=float).reshape(Nx, Ny)
        f = f / f.flat[np.argmax(np.abs(f))]
        beta = np.sqrt(b2)
        par = float(np.sum(f * f[::-1, :]) / np.sum(f * f)) if sym else float("nan")
        modes.append(Mode(float(neff), float(beta), pol, float(lambda_nm), g, f, _ez(g, f, beta, pol), par))
    count = len(modes)
    info = {"n_clad": n_clad, "n_clad_rows": n_rows, "n_clad_cols": n_cols, "mode_count": count,
            "mode_count_capped": count >= k, "grid": g}
    return modes[:n_modes], info


def fundamental(section, lambda_nm, pol="TE", res_nm=None, even=True, n_modes=4, n_clad=None):
    """Highest-n_eff guided mode (x-even when `even` and the window is symmetric); ValueError if none is guided."""
    modes, info = solve(section, lambda_nm, pol, n_modes=n_modes, res_nm=res_nm, n_clad=n_clad)
    for m in modes:
        if not even or not np.isfinite(m.parity) or m.parity > 0:
            return m, info
    raise ValueError(f"no guided {pol} mode at {lambda_nm:g} nm (n_clad {info['n_clad']:.4f})")


def group_index(section_fn, lambda_nm, pol="TE", res_nm=None, h_nm=5.0):
    """n_g = n_eff - lambda dn_eff/dlambda with dispersive materials (brief 3.2 item 2) [DR].

    section_fn(lambda_nm) -> CrossSection (same geometry; the materials are re-evaluated at each wavelength by build_grid).
    Central difference of half-width h_nm, falling back to one-sided when a material table ends. Returns (n_g, how)."""
    lam = float(lambda_nm)
    res = res_nm or lam / DEFAULT_RES_FRACTION         # keep the SAME grid at all three wavelengths

    def ne(l_):
        return fundamental(section_fn(l_), l_, pol, res)[0].n_eff
    n0 = ne(lam)
    try:
        dn = (ne(lam + h_nm) - ne(lam - h_nm)) / (2 * h_nm)
        how = "central"
    except ValueError:
        try:
            dn = (ne(lam + h_nm) - n0) / h_nm
            how = "forward"
        except ValueError:
            dn = (n0 - ne(lam - h_nm)) / h_nm
            how = "backward"
    return float(n0 - lam * dn), how
