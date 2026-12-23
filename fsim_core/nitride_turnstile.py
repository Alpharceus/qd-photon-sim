"""Real electron-hole turnstile loading for the InGaN/GaN nitride designs (drive.cycle_loading: turnstile).

The levels, field, thermal loop, rates and collection are those of the nitride evaluators (device._evaluate_nitride,
nitride_nanowire_device). This module supplies what the turnstile needs from them and nothing else:

* direct Coulomb integrals of the level solvers' own envelopes [DR], turnstile physics brief (2026-12-22) section 1,
      U_ab = (e^2 / 4 pi eps0 eps_r) int_0^inf dq F_a(q) F_b(q) G_ab(q),
      F(q) = int 2 pi r dr rho(r) J0(q r),   G_ab(q) = int int dz dz' f_a(z) f_b(z') exp(-q |z - z'|),
  exact for separable axisymmetric densities (an upper bracket: no correlation, no lead screening);
* the mapping of a resolved row to turnstile.DotParams (brief section 3);
* the bias cycle (turnstile_recipe), the photon statistics (turnstile.turnstile_cycle), the matched Poisson
  reference and the screen of the hard requirements (brief section 5).

The metallic-island screen (drive_mech.set_feasibility) is not used here. Energies meV, rates 1/ns, times ns,
lengths nm. Every number for these designs is a lower bound on g2: the model keeps s and p shells only.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0, jv, kve

from . import nitride_levels, nitride_nanowire_levels, turnstile as ts
from .dot_levels import HB2_2M0, finite_disk_2d
from .nitride_materials import band_edges, binary, ingaN
from .turnstile_recipe import auto_recipe, default_rates

K_C_MEV_NM = 1439.96448          # e^2 / (4 pi eps0) [V] CODATA
KAPPA = 0.86                     # s-p interaction relative to s-s [DR] brief section 1
K_REL_NS = 200.0                 # p -> s relaxation [E]
GAMMA_SF_NS = 0.01               # bright-dark spin flip [E]
D_BD_MEV = 0.25                  # bright-dark splitting [A]
DEFAULT_T_RC_NS = 0.1            # bias edge [A]
MIN_NX = 0.05                    # X photons per cycle for a pass
MIN_FLUX_S = 1000.0              # collected photons/s for a pass
CAP_LIMIT = 1e-2                 # p-cap occupation above which the g2 is a lower bound

NOTE_B_RES = ("drive.b_res is forced to 0 in turnstile loading: the multi-photon events it stood for are computed by "
              "the turnstile model")
NOTE_BACKGROUND = "bypass-current background not modelled; g2 is a lower bound on that account too"
NOTE_TERMINALS = ("the card does not declare a third terminal (drive.turnstile.terminals absent): 3 assumed, "
                  "independent electron and hole control not declared")
NOTE_FILTER = ("the filter is a top-hat centred on the X line: cavity detuning and filter.dx are not represented")


# ---------------------------------------------------------------- card leaf

def parse_config(raw) -> dict:
    """drive.turnstile {terminals: 2|3, lever_arm, t_rc_ns} -> {terminals, declared, lever_arm, t_rc_ns}."""
    if not isinstance(raw, dict):
        raise ValueError("drive.turnstile must be a mapping")
    unknown = sorted(set(raw) - {"terminals", "lever_arm", "t_rc_ns"}, key=str)
    if unknown:
        raise ValueError("unknown drive.turnstile keys: " + ", ".join(map(str, unknown)))

    def number(name, rule, ok):
        v = raw[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not ok(v):
            raise ValueError(f"drive.turnstile.{name} must be {rule}, got {v!r}")
        return float(v)

    terminals = raw.get("terminals")
    if terminals is not None:
        if isinstance(terminals, bool) or terminals not in (2, 3):
            raise ValueError(f"drive.turnstile.terminals must be 2 or 3, got {terminals!r}")
        if terminals == 2:
            raise ValueError("drive.turnstile.terminals = 2 is not supported: seed-and-hold needs independent "
                             "electron and hole control")
    lever = number("lever_arm", "in (0, 1)", lambda v: 0.0 < v < 1.0) if raw.get("lever_arm") is not None else None
    t_rc = number("t_rc_ns", ">= 0", lambda v: v >= 0.0) if raw.get("t_rc_ns") is not None else DEFAULT_T_RC_NS
    return {"terminals": 3, "declared": terminals is not None, "lever_arm": lever, "t_rc_ns": t_rc}


# ------------------------------------------------------- Coulomb integrals

def radial_density(kind, R_nm, E_meV=None, V_meV=None, m_in=None, m_out=None, l=0, j=None):
    """(r, rho) with int 2 pi r rho dr = 1. kind 'hard': J_l(j r / R); 'finite': J_l(k r) inside the disc and
    K_l(q r) outside (the matching of dot_levels.finite_disk_2d)."""
    if kind == "hard":
        r = np.linspace(0.0, R_nm, 3001)
        w = jv(l, j * r / R_nm) ** 2
    else:
        k = math.sqrt(m_in * E_meV / HB2_2M0)
        q = math.sqrt(m_out * (V_meV - E_meV) / HB2_2M0)
        r_in = np.linspace(0.0, R_nm, 2001)
        r_out = R_nm + np.linspace(0.0, min(30.0 / q, 200.0), 2001)[1:]
        r = np.concatenate([r_in, r_out])
        tail = jv(l, k * R_nm) * kve(l, q * r_out) / kve(l, q * R_nm) * np.exp(-q * (r_out - R_nm))
        w = np.concatenate([jv(l, k * r_in), tail]) ** 2
    return r, w / np.trapezoid(2 * np.pi * r * w, r)


def q_grid(R_nm: float) -> np.ndarray:
    """Momentum grid (1/nm); wider below 5 nm radius."""
    return np.linspace(1e-4, 8.0 if R_nm >= 5.0 else 14.0, 1601)


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


def form(r: np.ndarray, rho: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """F(q) = int 2 pi r dr rho(r) J0(q r), trapezoid rule, all q at once."""
    w = 2 * np.pi * r * rho * _trapezoid_weights(r)
    return np.concatenate([j0(np.outer(Q[i:i + 200], r)) @ w for i in range(0, len(Q), 200)])


def z_density(z, psi, lim=9.0, n=361):
    """psi^2 on a uniform grid over [-lim, lim] nm, normalised."""
    zz = np.linspace(-lim, lim, n)
    f = np.interp(zz, z, psi * psi)
    return zz, f / np.trapezoid(f, zz)


def G_kernel(z, fa, fb, Q):
    """G_ab(q) for two densities on the same uniform grid z: the double sum is collected by |z - z'|."""
    wa = fa * np.gradient(z)
    wb = fb * np.gradient(z)
    c = np.correlate(wa, wb, mode="full")               # lags -(n-1) .. (n-1)
    n = len(z)
    by_lag = c[n - 1:].copy()
    by_lag[1:] += c[n - 2::-1]
    dz = (z[-1] - z[0]) / (n - 1)
    return np.exp(-np.outer(Q, dz * np.arange(n))) @ by_lag


def coulomb_U(Fa, Fb, Gab, Q, eps_r: float) -> float:
    return K_C_MEV_NM / eps_r * float(np.trapezoid(Fa * Fb * Gab, Q))


def _finite_s(R_nm, V_meV, m_in, m_out):
    d = finite_disk_2d(V_meV, R_nm, m_in, m_out)
    return radial_density("finite", R_nm, d.E0_meV, V_meV, m_in, m_out)


def _planar_envelopes(s, T_K, lv):
    """The pieces of nitride_levels._levels_cached / _qw_levels that give the envelopes: (in-plane e, h),
    (z, psi_e), (z, psi_h), eps_r, disc radius."""
    d, m = ingaN(s.x_in), binary("GaN")
    d_ez, d_exy, d_hz, d_hxy = nitride_levels._growth_masses(d, s.orientation)
    m_ez, m_exy, m_hz, m_hxy = nitride_levels._growth_masses(m, s.orientation)
    h_eff, r_eff, _, _ = nitride_levels._geometry(s)
    de = band_edges(d, T_K, substrate=m, strain_fraction=s.strain_fraction, vbo_InN_GaN_eV=s.vbo_InN_GaN_eV,
                    strain_c_fraction=s.strain_c_fraction)
    be = band_edges(m, T_K, substrate=m)
    Ve = be["Ec_eV"] - de["Ec_eV"]
    Vh = de["Ev_eV"] - be["Ev_eV"]
    F = lv.field_kVcm
    z_state = nitride_levels._z_state
    ee, _, ce, _, ze, pe = z_state(h_eff, Ve, d_ez, m_ez, F, -1)
    eh, _, ch, _, zh, ph = z_state(h_eff, Vh, d_hz, m_hz, F, +1)
    if s.geometry_type == "qw_fluctuation":             # dot column against the surrounding well
        er = z_state(s.wl_thickness_nm, Ve, d_ez, m_ez, F, -1)[0]
        hr = z_state(s.wl_thickness_nm, Vh, d_hz, m_hz, F, +1)[0]
        V_e, V_h, out_e, out_h, eps = (er - ee) * 1e3, (hr - eh) * 1e3, d_exy, d_hxy, d.eps_r
    else:
        V_e, V_h, out_e, out_h, eps = (ce - ee) * 1e3, (ch - eh) * 1e3, m_exy, m_hxy, (d.eps_r + m.eps_r) / 2
    radial = (_finite_s(r_eff, V_e, d_exy, out_e), _finite_s(r_eff, V_h, d_hxy, out_h))
    return radial, (ze, pe), (zh, ph), eps, r_eff


def _nanowire_envelopes(s, T_K, lv):
    """The same for nitride_nanowire_levels._once (hard-wall full core, or a finite disc inside it)."""
    d, g = ingaN(s.x_in), binary("GaN")
    de = band_edges(d, T_K, substrate=g, strain_fraction=0 if s.strain_bound == "relaxed" else 1,
                    vbo_InN_GaN_eV=s.vbo_InN_GaN_eV, strain_c_fraction=s.strain_c_fraction)
    ge = band_edges(g, T_K, substrate=g)
    bare_e = ge["Ec_eV"] - de["Ec_eV"]
    bare_h = de["Ev_eV"] - ge["Ev_eV"]
    F = lv.field_kVcm
    z_state = nitride_levels._z_state
    disc = s.disc_radius_nm is not None and s.disc_radius_nm < s.core_radius_nm
    if disc:
        R = s.disc_radius_nm
    else:
        R = s.core_radius_nm
        ep = nitride_nanowire_levels._ep
        bare_e = bare_e + ep(g.me_xy, R) / 1000 - ep(d.me_xy, R) / 1000
        bare_h = bare_h + ep(g.mh_xy, R) / 1000 - ep(d.mh_xy, R) / 1000
    ee, _, ce, _, z, pe = z_state(s.height_nm, bare_e, d.me_z, g.me_z, F, -1)
    eh, _, ch, _, zh, ph = z_state(s.height_nm, bare_h, d.mh_z, g.mh_z, F, 1)
    if disc:
        radial = (_finite_s(R, (ce - ee) * 1e3, d.me_xy, g.me_xy), _finite_s(R, (ch - eh) * 1e3, d.mh_xy, g.mh_xy))
    else:
        hard = radial_density("hard", R, j=nitride_nanowire_levels.J01)
        radial = (hard, hard)
    return radial, (z, pe), (zh, ph), d.eps_r, R


@lru_cache(maxsize=256)
def coulomb_integrals(system, T_K: float) -> tuple:
    """(U_ee, U_hh, U_eh) in meV of a NitrideDotSystem or NitrideNanowireSystem at T_K (its own bias field)."""
    if isinstance(system, nitride_levels.NitrideDotSystem):
        lv, envelopes = nitride_levels.levels(system, T_K), _planar_envelopes
    else:
        lv, envelopes = nitride_nanowire_levels.levels(system, T_K), _nanowire_envelopes
    if not lv.valid:
        raise ValueError("turnstile: levels are invalid: " + "; ".join(lv.invalid_reasons))
    (rad_e, rad_h), (ze, pe), (zh, ph), eps, R = envelopes(system, T_K, lv)
    Q = q_grid(R)
    z, fe = z_density(ze, pe)
    _, fh = z_density(zh, ph)
    Fe, Fh = form(*rad_e, Q), form(*rad_h, Q)
    return (coulomb_U(Fe, Fe, G_kernel(z, fe, fe, Q), Q, eps),
            coulomb_U(Fh, Fh, G_kernel(z, fh, fh, Q), Q, eps),
            coulomb_U(Fe, Fh, G_kernel(z, fe, fh, Q), Q, eps))


# ------------------------------------------------------------ DotParams map

def dot_params(row: dict, name: str = "nitride") -> ts.DotParams:
    """Brief section 3. row: U_ee, U_hh, U_eh, D_e, D_h, B_e, B_h (meV), nu_ns (escape attempt rate),
    Gamma_r_ns (resolved X rate), k_nr_ns (photonless loss, never the thermal escape rate), delta_xx_meV (planar card
    leaf, E_XX = E_X - delta_xx; None for the nanowire, which takes the Hartree XX offset)."""
    U_ee, U_hh, U_eh = row["U_ee"], row["U_hh"], row["U_eh"]
    for key in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "Gamma_r_ns"):
        if not (math.isfinite(row[key]) and row[key] > 0.0):
            raise ValueError(f"turnstile: {key} must be finite and > 0, got {row[key]!r} (no bound p shell or no "
                             "radiative rate: the model has no number)")
    for key in ("B_e", "B_h", "nu_ns", "k_nr_ns"):
        if not (math.isfinite(row[key]) and row[key] >= 0.0):
            raise ValueError(f"turnstile: {key} must be finite and >= 0, got {row[key]!r}")
    xx = (U_ee + U_hh - 2 * U_eh) if row["delta_xx_meV"] is None else -float(row["delta_xx_meV"])
    offsets = {"X": 0.0, "X-": U_ee - U_eh, "X+": U_hh - U_eh, "XX": xx, "M": xx}
    return ts.DotParams(U_ee=U_ee, U_hh=U_hh, U_eh=U_eh, kappa=KAPPA, D_e=row["D_e"], D_h=row["D_h"],
                        B_e=row["B_e"], B_h=row["B_h"], nu=row["nu_ns"], Gamma_r=row["Gamma_r_ns"], k_rel=K_REL_NS,
                        gamma_sf=GAMMA_SF_NS, d_bd=D_BD_MEV, line_offsets=offsets, name=name, k_nr=row["k_nr_ns"],
                        tags={"U": "DR: direct Coulomb integrals of the level solver envelopes (upper bracket)",
                              "kappa": "DR", "D_e": "DR", "D_h": "DR", "B_e": "DR", "B_h": "DR", "nu": "DR from an A model",
                              "k_rel": "E", "gamma_sf": "E", "d_bd": "A"})


# ------------------------------------------------------------------- recipe

def recipe(dot: ts.DotParams, T_K: float) -> dict:
    """The shared auto seed-and-hold cycle of `dot` at T_K."""
    kT = ts.KB_MEV_K * T_K
    cold = kT <= min(dot.U_ee, dot.U_hh, dot.U_eh) / 20.0
    Ge, Gh = default_rates(float(dot.Gamma_r), cold)
    x_seed, x_hold, y_hold, times = auto_recipe(dot, kT, cold, Ge, Gh)
    return {"cold": cold, "Gamma_e": Ge, "Gamma_h": Gh, "x_seed": x_seed, "x_hold": x_hold, "y_hold": y_hold,
            "times_ns": times,
            "regime": "deterministic" if 3.0 * kT <= x_seed <= dot.U_ee - 3.0 * kT else "thermally seeded",
            "phases": ts.seed_and_hold(dot, T_K, x_seed, x_hold, y_hold, *times)}


# ---------------------------------------------------------- Poisson pairing

def matched_poisson(dot, T_K, fwhm_meV, period_ns, filter_scale, target_nx, cap_p=2) -> dict:
    """Poisson-loaded reference of the same dot at the same X photons per cycle. N_X(mu) is not monotonic for a
    shallow dot, so mu is scanned first and the root is taken on the rising branch; when the target is never reached
    the values at the brightest mu are returned with matched False."""
    cache = {}

    def run(mu):
        if mu not in cache:
            cache[mu] = ts.poisson_reference(dot, T_K, fwhm_meV, mu, period_ns,
                                             filter_scale=0.0 if filter_scale is None else filter_scale, cap_p=cap_p)
        return cache[mu]

    def pack(mu, matched, note):
        o = run(mu)
        every = filter_scale is None
        return {"matched": matched, "mu": mu, "note": note, "g2_all": o["g2_all"],
                "g2_filtered": o["g2_all"] if every else o["g2_filtered"], "n_emitted_X": o["n_emitted"],
                "n_detected": sum(o["n_by_line"].values()) if every else o["n_detected"]}

    if not target_nx > 1e-9:
        return {"matched": False, "mu": None, "note": "not reached: no X photons to match", "g2_all": math.nan,
                "g2_filtered": math.nan, "n_emitted_X": 0.0, "n_detected": 0.0}

    def miss(mu):
        return (run(mu)["n_emitted"] if mu > 0.0 else 0.0) - target_nx

    def solve(lo, hi):
        mu = float(brentq(miss, lo, hi, xtol=1e-12, rtol=1e-8))
        return pack(mu, True, "")

    grid = [2.0 ** k for k in range(-8, 7)]
    for i, mu in enumerate(grid):
        if miss(mu) >= 0.0:
            return solve(grid[i - 1] if i else 0.0, mu)
    i = max(range(len(grid)), key=lambda j: run(grid[j])["n_emitted"])
    lo, hi = grid[i - 1] if i else 0.0, grid[min(i + 1, len(grid) - 1)]
    top = minimize_scalar(lambda m: -miss(m), bounds=(lo, hi), method="bounded", options={"xatol": 1e-4 * hi})
    best = float(top.x) if -top.fun > miss(grid[i]) else grid[i]
    if miss(best) >= 0.0:
        return solve(lo, best)
    return pack(best, False, f"not reached: the Poisson pump cannot reach {target_nx:.3g} X photons per cycle; "
                             "values at its brightest mu")


# --------------------------------------------------------------- evaluation

def _json(v):
    """Plain JSON types; NaN / inf -> None."""
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (str, bool, int, type(None))):
        return v
    v = float(v)
    return v if math.isfinite(v) else None


def evaluate(dot: ts.DotParams, T_K: float, fwhm_meV: float, filter_scale, config: dict, rc_ns=None) -> dict:
    """One turnstile row. filter_scale: top-hat width in linewidths, None = collect every line. rc_ns: the device's
    RC time when the drive has one. Returns plain numbers (NaN allowed) plus `det_by_line` (detected photons per
    cycle by line, before any collection factor); `scalars` gives the JSON block."""
    kT = ts.KB_MEV_K * T_K
    r = recipe(dot, T_K)
    t_rc = config["t_rc_ns"]
    res = ts.Reservoirs(r["Gamma_e"], r["Gamma_h"], t_rc_ns=t_rc)
    phases = r["phases"]
    cap_p = 3 if dot.D_h < kT else 2
    every = filter_scale is None
    out = ts.turnstile_cycle(dot, res, phases, T_K, fwhm_meV, filter_scale=0.0 if every else filter_scale,
                             cap_p=cap_p)
    trans = {l: 1.0 for l in ts.LINES} if every else out["transmissions"]
    n_by_line = out["n_by_line"]
    det_by_line = {l: trans[l] * n_by_line[l] for l in ts.LINES}
    n_all = sum(n_by_line.values())
    g2 = out["g2_all"] if every else out["g2_filtered"]
    nx = out["n_emitted"]
    period = out["period_ns"]
    cap_occ = float(sum(p for p, s in zip(out["p_start"], ts._states(cap_p)) if s[1] == cap_p or s[3] == cap_p))
    eps_th = ts.error_budget(dot, res, phases, T_K)["eps_th"]
    gstar = fwhm_meV / ts.HBAR_MEV_NS
    decay = dot.Gamma_r + dot.k_nr
    ceiling = decay / (decay + gstar)
    U_min = min(dot.U_ee, dot.U_hh, dot.U_eh)

    shortest = min(p.dt_ns for p in phases)
    edge = max(t_rc, rc_ns or 0.0)
    g_max = ts.HBAR_MEV_NS * max(r["Gamma_e"], r["Gamma_h"])
    g_lim = 0.1 * min(kT, U_min)

    def item(value, limit, ok, rule):
        return {"value": value, "limit": limit, "pass": bool(ok), "rule": rule}

    screen = {
        "charging": item(U_min, 3 * kT, U_min >= 3 * kT, "U_min >= 3 kT (meV)"),
        "electron_shell": item(dot.D_e, 3 * kT, dot.D_e >= 3 * kT, "D_e >= 3 kT (meV)"),
        "depth": item(eps_th, 0.1, eps_th <= 0.1, "eps_th <= 0.1"),
        "tunnel_rate": item(g_max, g_lim, g_max < g_lim, "hbar Gamma < 0.1 min(kT, U_min) (meV)"),
        "bias_edge": item(edge, shortest / 3, edge <= shortest / 3 * (1 + 1e-9),
                          "max(t_rc, device RC) <= shortest phase / 3 (ns)"),
        "control": item(config["terminals"] if config["declared"] else None, 3, config["declared"],
                        "third terminal declared on the card"),
    }

    reasons = []
    if dot.D_h < kT:
        reasons.append(f"D_h = {dot.D_h:.3g} meV < kT = {kT:.3g} meV: hole shells above p are thermally occupied")
    if cap_occ > CAP_LIMIT:
        reasons.append(f"p-cap occupation {cap_occ:.3g} > {CAP_LIMIT:g}: the two-shell truncation is not converged")

    notes = [NOTE_B_RES, NOTE_BACKGROUND] + list(out["notes"])
    if not config["declared"]:
        notes.append(NOTE_TERMINALS)
    if config["lever_arm"] is not None:
        notes.append("drive.turnstile.lever_arm is not used with three terminals")
    if r["regime"] == "thermally seeded":
        notes.append("thermally seeded regime: the seed bias is not 3 kT inside the single-electron window")
    if dot.U_eh < max(dot.U_ee, dot.U_hh):
        notes.append("U_eh < max(U_ee, U_hh): trions and biexciton are unbound")
    width = fwhm_meV + ts.HBAR_MEV_NS * decay
    closest = min(abs(dot.line_offsets[l]) for l in ("X-", "X+", "XX"))
    if width > closest:
        notes.append(f"linewidth {width:.3g} meV exceeds the nearest line offset {closest:.3g} meV: the filter cannot "
                     "separate the lines")
    if rc_ns is not None and rc_ns > t_rc:
        notes.append(f"device RC {rc_ns:.3g} ns is longer than the simulated bias edge {t_rc:.3g} ns")

    poisson = matched_poisson(dot, T_K, fwhm_meV, period, filter_scale, nx, cap_p)
    return {"dot": dot, "kT_meV": kT, "recipe": r, "t_rc_ns": t_rc, "period_ns": period, "cap_p": cap_p,
            "g2": g2, "g2_filtered": g2, "g2_all": out["g2_all"], "N_X": nx, "N_all": n_all,
            "N_detected": sum(det_by_line.values()), "det_by_line": det_by_line, "n_by_line": n_by_line,
            "transmissions": trans, "regime": r["regime"], "cap_occupation": cap_occ, "eps_th": eps_th,
            "hom_ceiling": ceiling, "fwhm_meV": fwhm_meV, "filter_scale": filter_scale, "poisson": poisson,
            "screen": screen, "lower_bound": bool(reasons), "lower_bound_reasons": reasons, "notes": notes}


def passes(row: dict, g2: float, flux_s: float) -> bool:
    """All hard requirements, no lower-bound flag, g2 < 0.5 and at most half the matched Poisson value, N_X and
    collected flux above their floors."""
    q = row["poisson"]
    return bool(all(c["pass"] for c in row["screen"].values()) and not row["lower_bound"]
                and g2 < 0.5 and (not q["matched"] or g2 <= 0.5 * q["g2_filtered"])
                and row["N_X"] >= MIN_NX and flux_s >= MIN_FLUX_S)


def scalars(row: dict, extra_notes=()) -> dict:
    """The JSON block scalars["turnstile"]."""
    d, r = row["dot"], row["recipe"]
    energies = {f"{n}_meV": getattr(d, n) for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}
    energies.update(kappa=d.kappa, nu_ns=d.nu, Gamma_r_ns=d.Gamma_r, k_nr_ns=d.k_nr, line_offsets_meV=d.line_offsets)
    cycle = {k: r[k] for k in ("cold", "Gamma_e", "Gamma_h", "x_seed", "x_hold", "y_hold", "times_ns")}
    cycle.update(t_rc_ns=row["t_rc_ns"], phases=[{"dt_ns": p.dt_ns, "x_meV": p.x_meV, "y_meV": p.y_meV}
                                                 for p in r["phases"]])
    keys = ("kT_meV", "period_ns", "cap_p", "g2_filtered", "g2_all", "N_X", "N_all", "N_detected", "n_by_line",
            "transmissions", "regime", "cap_occupation", "eps_th", "hom_ceiling", "fwhm_meV", "filter_scale", "poisson",
            "screen", "lower_bound", "lower_bound_reasons")
    out = {k: row[k] for k in keys}
    out.update(energies=energies, recipe=cycle, notes=row["notes"] + list(extra_notes))
    return _json(out)
