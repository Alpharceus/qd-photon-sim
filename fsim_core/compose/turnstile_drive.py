"""Electrical turnstile drive ("M-4 SET/turnstile") of the composable engine: parameters, default bias-cycle recipe,
`resolve` and the `turnstile` solver. The physics is fsim_core/turnstile.py (sequential-tunnelling master equation); this
module only wires the engine's emitter and rates into it.

Flow: the drive planner (drives.py) puts the raw parameters in plan.inputs["turnstile"]; engine._prepare calls
`resolve`, which builds the DotParams, Reservoirs and phases (plan.inputs["turnstile_resolved"]) and sets
f_rep_MHz = 1e3 / period; `TurnstileSolver` runs `turnstile_cycle` on them.

[DR] recipe and counting relations: turnstile physics brief section 17 (2026-12-22). Dot and leads both sit at the spec
temperature T_K [A]. Rates 1/ns, energies meV, times ns unless a name says otherwise.
"""
from __future__ import annotations

import math
from dataclasses import replace

from scipy.optimize import brentq

from .. import turnstile as ts
from ..turnstile_recipe import auto_recipe, default_rates
from .params import ParamSpec
from .registry import Solver
from .types import DrivePlan, SolverResult

MECHANISM = "M-4 SET/turnstile"
NAN = float("nan")

_PRESETS = {"inas_gaas_sk": ts.INAS_GAAS, "gan_aln": ts.GAN_ALN}       # material kind -> energies on file
_WIDTH_CURVES = {**{k: d.name for k, d in _PRESETS.items()},                                  # -> linewidth_meV name
                 **dict.fromkeys(("ingaasp_inp", "inas_inalas_inp", "inas_inp_solved"), "InGaAsP/InP")}   # borrowed [E]
_ENERGY_NAMES = ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")
_SEED_NAMES = ("x_seed_meV", "x_hold_meV", "y_hold_meV", "t_reset_ns", "t_seed_ns", "t_hold_ns")
_TWO_NAMES = ("x0_meV", "y0_meV", "dV_meV", "lever_arm", "t1_ns", "t2_ns")
_COMMON_NAMES = ("turnstile_protocol", "Gamma_e_ns", "Gamma_h_ns", "line_filter", "bias_edge_ps", "turnstile_energies")


# ------------------------------------------------------------------ parameters
def _P(name, unit, default, tex, help, *, lo=None, hi=None, tag="A", source="turnstile recipe default [A]",
       choices=None, extra_if=None):
    return ParamSpec(name, unit, default, lo=lo, hi=hi, tag=tag, source=source, help=help, tex=tex, choices=choices,
                     sweepable=choices is None, group="advanced" if extra_if else "main",
                     visible_if={"mechanism": [MECHANISM], **(extra_if or {})})


_SEED = {"turnstile_protocol": ["seed_hold"]}
_TWO = {"turnstile_protocol": ["two_terminal"]}
_MANUAL = {"turnstile_energies": ["manual"]}
_SRC_A5 = ("two-terminal bias cycle optimised numerically for GaN/AlN at 300 K with the pre-revision preset energies "
           "(U_ee 63, U_hh 95, U_eh 75, D_e 42, D_h 17 meV) [DR]")


def _energy_param(name, tex, help):
    dot = ts.INAS_GAAS
    src = dot.tags[name]
    return _P(f"{name}_meV", "meV", getattr(dot, name), tex, help, lo=0.0, hi=1500.0, tag=src.split(":", 1)[0],
              source=f"InAs/GaAs value, {src}", extra_if=_MANUAL)


def params() -> list:
    """ParamSpecs of the turnstile, appended to drive electrical_pulsed."""
    return [
        _P("turnstile_protocol", "", "auto", r"\mathrm{protocol}",
           "Bias cycle: auto = seed-and-hold from the recipe at this temperature; seed_hold = the same three phases with "
           "entered biases and times; two_terminal = one voltage knob, two phases. The entered protocols need both tunnel "
           "rates.", choices=("auto", "seed_hold", "two_terminal")),
        _P("Gamma_e_ns", "1/ns", 0.0, r"\Gamma_e",
           r"Electron tunnel rate $\Gamma_e$ per spin-orbital; 0 = recipe ($0.2\,\Gamma_r$).", lo=0.0, hi=1000.0),
        _P("Gamma_h_ns", "1/ns", 0.0, r"\Gamma_h",
           r"Hole tunnel rate $\Gamma_h$ per spin-orbital; 0 = recipe ($20\,\Gamma_r$ for $k_{\mathrm B}T \le U_{\min}/20$, "
           r"else $2\,\Gamma_r$).", lo=0.0, hi=1000.0),
        _P("line_filter", "1", 1.0, r"w_{\mathrm f}/w",
           "Collection filter width in linewidths, centred on the X line; 0 = collect every line.", lo=0.0, hi=20.0),
        _P("bias_edge_ps", "ps", 100.0, r"t_{\mathrm{RC}}",
           r"Exponential bias edge time $t_{\mathrm{RC}}$ of the drive.", lo=0.0, hi=5000.0),
        _P("x_seed_meV", "meV", 14.8, r"x_{\mathrm{seed}}",
           r"Electron bias $x = \mu_n - \epsilon_{es}$ of the seed phase.", lo=-500.0, hi=500.0, extra_if=_SEED),
        _P("x_hold_meV", "meV", -20.1, r"x_{\mathrm{hold}}",
           r"Electron bias $x$ of the reset and hold phases.", lo=-500.0, hi=500.0, extra_if=_SEED),
        _P("y_hold_meV", "meV", -19.7, r"y_{\mathrm{hold}}",
           r"Hole bias $y = \mu_p - \epsilon_{hs}$ of the hold phase.", lo=-500.0, hi=500.0, extra_if=_SEED),
        _P("t_reset_ns", "ns", 0.3, r"t_{\mathrm{reset}}", "Reset phase (holes off).", lo=0.001, hi=1000.0,
           extra_if=_SEED),
        _P("t_seed_ns", "ns", 20.0, r"t_{\mathrm{seed}}", "Electron seed phase (holes off).", lo=0.001, hi=1000.0,
           extra_if=_SEED),
        _P("t_hold_ns", "ns", 7.0, r"t_{\mathrm{hold}}", "Hole loading and emission phase.", lo=0.001, hi=1000.0,
           extra_if=_SEED),
        _P("x0_meV", "meV", -39.8, r"x_0", "Electron bias of the first phase.", lo=-500.0, hi=500.0, tag="DR",
           source=_SRC_A5, extra_if=_TWO),
        _P("y0_meV", "meV", 21.2, r"y_0", "Hole bias of the first phase.", lo=-500.0, hi=500.0, tag="DR",
           source=_SRC_A5, extra_if=_TWO),
        _P("dV_meV", "meV", -150.9, r"e\,\Delta V",
           r"Voltage step: the second phase sits at $(x_0 + \alpha\,e\Delta V,\; y_0 + (1-\alpha)\,e\Delta V)$.",
           lo=-1000.0, hi=1000.0, tag="DR", source=_SRC_A5, extra_if=_TWO),
        _P("lever_arm", "1", 0.8, r"\alpha_{\mathrm L}", r"Lever arm $\alpha$ of the electron side.", lo=0.01, hi=0.99,
           tag="DR", source=_SRC_A5, extra_if=_TWO),
        _P("t1_ns", "ns", 5.1, r"t_1", "First phase duration.", lo=0.001, hi=1000.0, tag="DR", source=_SRC_A5,
           extra_if=_TWO),
        _P("t2_ns", "ns", 7.0, r"t_2", "Second phase duration.", lo=0.001, hi=1000.0, tag="DR", source=_SRC_A5,
           extra_if=_TWO),
        _P("turnstile_energies", "", "material", r"\mathrm{energies}",
           "Charging energies and level positions: material = the values on file (InAs/GaAs, GaN/AlN; for GaN/AlN the "
           "charging energies, hole shell gap and level depths are unsourced estimates) or, for the dots with "
           "calculated levels (InGaAsP/InP, InAs/InAlAs, InAs/InP), from the level solver; manual = the entries below.", choices=("material", "manual")),
        _energy_param("U_ee", r"U_{ee}", "Electron-electron charging energy."),
        _energy_param("U_hh", r"U_{hh}", "Hole-hole charging energy."),
        _energy_param("U_eh", r"U_{eh}", "Electron-hole attraction."),
        _energy_param("D_e", r"\Delta_e", "Electron s to p shell spacing."),
        _energy_param("D_h", r"\Delta_h", "Hole s to p shell spacing."),
        _energy_param("B_e", r"B_e", "Electron confinement depth (over-barrier capture and escape)."),
        _energy_param("B_h", r"B_h", "Hole confinement depth (over-barrier capture and escape)."),
    ]


def plan_inputs(g) -> dict:
    """Raw turnstile parameters read through the drive's getter `g`: the common ones plus those of the chosen
    protocol and energy source."""
    names = list(_COMMON_NAMES)
    protocol, energies = g("turnstile_protocol"), g("turnstile_energies")
    if protocol == "seed_hold":
        names += _SEED_NAMES
    elif protocol == "two_terminal":
        names += _TWO_NAMES
    if energies == "manual":
        names += [f"{n}_meV" for n in _ENERGY_NAMES]
    return {n: g(n) for n in names}


# ------------------------------------------------------------------ resolve
def _dot(p, em, rt, material_kind):
    if p["turnstile_energies"] == "manual":
        v = {n: float(p[f"{n}_meV"]) for n in _ENERGY_NAMES}
        offsets = {**ts.INAS_GAAS.line_offsets, "X-": v["U_ee"] - v["U_eh"], "X+": v["U_hh"] - v["U_eh"]}
        base = replace(ts.INAS_GAAS, **v, line_offsets=offsets, name="manual",
                       tags={n: "A: entered by the user" for n in _ENERGY_NAMES})
    elif em.solved is not None:
        if em.solved.params is None:
            raise ValueError(em.solved.error)
        base = em.solved.params
    else:
        base = _PRESETS.get(material_kind)
        if base is None:
            raise ValueError(f"turnstile: no charging energies are on file for material {material_kind!r} (only "
                             f"{sorted(_PRESETS)}); set drive.turnstile_energies to \"manual\"")
    for n in ("U_ee", "U_hh", "U_eh"):
        if not getattr(base, n) > 0.0:
            raise ValueError(f"turnstile: {n}_meV must be > 0, got {getattr(base, n)!r}")
    offsets = {**base.line_offsets, "XX": float(em.delta_xx_meV), "M": float(em.delta_xx_meV)}
    return replace(base, Gamma_r=float(rt.Gamma_ns), k_nr=float(rt.k_nr_ns), line_offsets=offsets)


def resolve(plan: DrivePlan, em, rt, T_K: float, material_kind: str) -> DrivePlan:
    """Fill a turnstile plan with DotParams, Reservoirs, phases, f_rep_MHz and the regime label; identity for any
    other plan. Raises ValueError (naming the parameter) where the sequential-tunnelling model has no number."""
    p = plan.inputs.get("turnstile")
    if p is None or "turnstile_resolved" in plan.inputs:
        return plan
    T = float(T_K)
    dot = _dot(p, em, rt, material_kind)
    Gr = float(dot.Gamma_r)
    if not Gr > 0.0:
        raise ValueError(f"turnstile: Gamma_r (the radiative rate) must be > 0, got {Gr!r}")
    kT = ts.KB_MEV_K * T
    U_min = min(dot.U_ee, dot.U_hh, dot.U_eh)
    cold = kT <= U_min / 20.0
    protocol = p["turnstile_protocol"]
    Ge, Gh = float(p["Gamma_e_ns"]), float(p["Gamma_h_ns"])
    if protocol != "auto":
        for name, v in (("Gamma_e_ns", Ge), ("Gamma_h_ns", Gh)):
            if not v > 0.0:
                raise ValueError(f"turnstile: {name} must be > 0 for the {protocol} protocol, got {v!r}")
    Ge = Ge or default_rates(Gr, cold)[0]
    Gh = Gh or default_rates(Gr, cold)[1]
    fast_name, fast = ("Gamma_e_ns", Ge) if Ge >= Gh else ("Gamma_h_ns", Gh)
    if ts.HBAR_MEV_NS * fast >= min(kT, U_min):
        raise ValueError(f"turnstile: {fast_name} = {fast:.4g}/ns gives hbar Gamma = {ts.HBAR_MEV_NS * fast:.4g} meV >= "
                         f"min(kT, U_min) = {min(kT, U_min):.4g} meV: sequential tunnelling is not valid")

    notes = []
    if protocol == "two_terminal":
        phases = ts.two_terminal(float(p["x0_meV"]), float(p["y0_meV"]), float(p["dV_meV"]), float(p["lever_arm"]),
                                 float(p["t1_ns"]), float(p["t2_ns"]))
        regime = "two-terminal bias cycle"
    else:
        if protocol == "auto":
            x_seed, x_hold, y_hold, times = auto_recipe(dot, kT, cold, Ge, Gh)
        else:
            x_seed, x_hold, y_hold = (float(p[n]) for n in ("x_seed_meV", "x_hold_meV", "y_hold_meV"))
            times = tuple(float(p[n]) for n in ("t_reset_ns", "t_seed_ns", "t_hold_ns"))
        phases = ts.seed_and_hold(dot, T, x_seed, x_hold, y_hold, *times)
        regime = "deterministic" if 3.0 * kT <= x_seed <= dot.U_ee - 3.0 * kT else "thermally seeded"
        if regime == "thermally seeded":
            notes.append("turnstile: thermally seeded regime (the seed bias is not 3 kT inside the single-electron "
                         "window), not a deterministic electron load")
    res = ts.Reservoirs(Ge, Gh, t_rc_ns=float(p["bias_edge_ps"]) * 1e-3)
    shortest = min(ph.dt_ns for ph in phases)
    if 3.0 * res.t_rc_ns > shortest * (1.0 + 1e-9):
        notes.append(f"turnstile: bias edge {res.t_rc_ns:.3g} ns is longer than a third of the shortest phase "
                     f"({shortest:.3g} ns)")
    if (p["turnstile_energies"] == "manual" or material_kind == "gan_aln"
            or any(dot.tags.get(n, "").split(":", 1)[0] in ("E", "DR") for n in _ENERGY_NAMES)):
        notes.append(f"turnstile: [E]/[DR] energies ({dot.name}): the charging energies, shell gaps and depths are not "
                     "measured values")
    if em.solved is not None:
        e = ", ".join(f"{n} {v:.1f}" for n, v in em.solved.energies.items())
        head = em.solved.text or (f"InGaAsP dot in InP (unmeasured; InGaAsP, not InAs): y_as = "
                                  f"{em.solved.y_as:.4f}")
        notes.append(f"turnstile: {head}, level-solver energies [meV] {e or 'unavailable'}"
                     + (" (not used: manual energies)" if p["turnstile_energies"] == "manual" else ""))
        if not em.solved.text and abs(em.solved.strain) > 0.02:
            notes.append(f"turnstile: InGaAsP dot strain {100.0 * em.solved.strain:.2f} % exceeds 2.0 % in magnitude")
    resolved = {"dot": dot, "res": res, "phases": phases, "regime": regime, "protocol": protocol,
                "material_kind": material_kind, "notes": notes}
    return replace(plan, f_rep_MHz=1e3 / sum(ph.dt_ns for ph in phases),
                   inputs={**plan.inputs, "turnstile_resolved": resolved})


def flag_two_filters(plan: DrivePlan, filter_width_meV: float) -> DrivePlan:
    """Note for a turnstile plan whose setup also carries a spectral window (engine._prepare calls it)."""
    r = plan.inputs.get("turnstile_resolved")
    if r is None or not (float(filter_width_meV) > 0.0 and float(plan.inputs["turnstile"]["line_filter"]) > 0.0):
        return plan
    note = ("turnstile: two filters in series (drive.line_filter inside the photon counting and setup.filter_width_meV "
            "on the collected light); set one of them to 0")
    return replace(plan, inputs={**plan.inputs, "turnstile_resolved": {**r, "notes": r["notes"] + [note]}})


# ------------------------------------------------------------------ solver
def _json(v):
    """Plain JSON types; NaN / inf -> None."""
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (str, bool, type(None))):
        return v
    if isinstance(v, int):
        return v
    v = float(v)
    return v if math.isfinite(v) else None


def _poisson(dot, T, fwhm, period, line_filter, target_nx):
    """Poisson-loaded reference of the same dot at the same period and filter, with mu solved so that its X photons
    per cycle equal target_nx. -> (dict | None, note)."""
    def run(mu):
        return ts.poisson_reference(dot, T, fwhm, mu, period, filter_scale=line_filter)

    def miss(mu):
        return run(mu)["n_emitted"] - target_nx

    hi = 1.0
    if target_nx > 1e-9:
        while miss(hi) < 0.0 and hi < 64.0:
            hi *= 2.0
    if not (target_nx > 1e-9 and miss(hi) >= 0.0):
        return None, (f"turnstile: the Poisson reference cannot be matched to {target_nx:.3g} X photons per cycle")
    mu = brentq(miss, 0.0, hi, xtol=1e-12, rtol=1e-10)
    out = run(mu)
    n_all = sum(out["n_by_line"].values())
    every = line_filter <= 0.0
    return dict(mu=mu, g2_filtered=out["g2_all"] if every else out["g2_filtered"], g2_all=out["g2_all"],
                n_emitted_X=out["n_emitted"], n_detected=n_all if every else out["n_detected"], n_all=n_all), None


class TurnstileSolver(Solver):
    name = "turnstile"
    label = "Turnstile bias cycle"
    summary = ("Sequential-tunnelling master equation of the electron-hole turnstile over one bias cycle: "
               "Coulomb blockade, temperature, line filter and HOM.")

    def supports(self, plan, em, rt):
        if "turnstile_resolved" not in plan.inputs:
            return False, "only resolved electrical turnstile plans (mechanism M-4 SET/turnstile)"
        return True, ""

    def run(self, plan, em, rt):
        r = plan.inputs["turnstile_resolved"]
        dot, res, phases = r["dot"], r["res"], r["phases"]
        T = float(plan.inputs["T_K"])
        line_filter = float(plan.inputs["turnstile"]["line_filter"])
        fwhm = ts.HBAR_MEV_NS * float(rt.gamma_star_ns)
        out = ts.turnstile_cycle(dot, res, phases, T, fwhm, filter_scale=line_filter, hom=True)
        n_all = sum(out["n_by_line"].values())
        every = line_filter <= 0.0
        g2_all = out["g2_all"]
        g2_sig = g2_all if every else out["g2_filtered"]
        n_det = n_all if every else out["n_detected"]
        nx = out["n_emitted"]
        budget = ts.error_budget(dot, res, phases, T)

        notes = list(r["notes"]) + [f"turnstile: {n}" for n in out["notes"]]
        if not 0.25 <= nx <= 0.5:
            notes.append(f"turnstile: {nx:.3g} X photons per cycle is outside 0.25 to 0.5"
                         + (" (reload contributes)" if nx > 0.5 else " (low yield)"))
        if budget["eps_th"] > 0.1:
            notes.append(f"turnstile: over-barrier estimate eps_th = {budget['eps_th']:.3g} > 0.1")
        width = fwhm + ts.HBAR_MEV_NS * (dot.Gamma_r + dot.k_nr)
        closest = min(abs(dot.line_offsets[l]) for l in ("X-", "X+", "XX"))
        if width > closest:
            notes.append(f"turnstile: linewidth {width:.3g} meV exceeds the nearest line offset {closest:.3g} meV: the "
                         "filter cannot separate the lines")
        ceiling = out["hom_dephasing_ceiling"]
        if ceiling < 1e-2:
            notes.append(f"turnstile: HOM dephasing ceiling {ceiling:.2g} < 0.01: no drive can raise it")
        if float(rt.F_P_eff) > 0.1:
            notes.append(f"turnstile: the same Purcell factor (F_P_eff = {float(rt.F_P_eff):.3g}) is applied to all "
                         "lines [A]")

        reasons = []
        curve_name = _WIDTH_CURVES.get(r["material_kind"])
        if curve_name is not None and T > 60.0:
            curve = ts.linewidth_meV(curve_name, T)
            if fwhm < 0.5 * curve:
                reasons.append(f"turnstile: the engine linewidth {fwhm:.3g} meV at {T:g} K is below half the "
                               f"{curve_name} linewidth curve ({curve:.3g} meV); set material.gamma_T_model = "
                               "\"lo_phonon\" with material.b_LO_meV, or enter the measured width")
        if not math.isfinite(g2_sig):
            reasons.append("turnstile: no detected photons, g2 is undefined")

        poisson, why = _poisson(dot, T, fwhm, out["period_ns"], line_filter, nx)
        if why:
            notes.append(why)

        bg = float(plan.inputs.get("bg_frac", 0.0) or 0.0)
        g2 = 1.0 - (1.0 - bg) ** 2 * (1.0 - g2_sig) if bg > 0.0 else g2_sig
        if bg > 0.0:
            notes.append("turnstile: bg_frac: g2 = 1 - rho^2 (1 - g2_signal), rho = 1 - bg_frac; HOM and n_ph are the "
                         "signal-only values [A]")
        # [DR] P(at least one photon) ~ <N> - <N (N - 1)>/2; counted Fano factor of the photons of all lines
        m2_all = g2_all * n_all ** 2 if math.isfinite(g2_all) else 0.0
        p_loaded = min(1.0, max(0.0, n_all - m2_all / 2.0))
        F_counted = 1.0 + n_all * (g2_all - 1.0) if math.isfinite(g2_all) else NAN

        info = dict(
            regime=r["regime"], protocol=r["protocol"], n_emitted_X=nx, n_detected=n_det, n_all=n_all,
            n_by_line=out["n_by_line"], g2_filtered=g2_sig, g2_all=g2_all, hom=out["hom"],
            hom_dephasing_ceiling=ceiling, hom_injection_factor=out["hom_injection_factor"],
            period_ns=out["period_ns"],
            phases=[dict(dt_ns=p.dt_ns, x_meV=p.x_meV, y_meV=p.y_meV) for p in phases],
            Gamma_e=res.Gamma_e, Gamma_h=res.Gamma_h,
            energies=dict(source=dot.name, **{f"{n}_meV": getattr(dot, n) for n in _ENERGY_NAMES},
                          kappa=dot.kappa, nu_ns=dot.nu, Gamma_r_ns=dot.Gamma_r, k_nr_ns=dot.k_nr,
                          line_offsets_meV=dot.line_offsets),
            error_budget=budget, poisson=poisson)
        extra = {"p_loaded": p_loaded, "g2_signal": g2_sig, "F_counted": F_counted, "turnstile": _json(info),
                 "notes": notes}
        return SolverResult(g2_0=float(g2), n_ph=float(n_det), I_single=float(out["hom"]), inversion=None,
                            extra=extra, valid=not reasons, reasons=tuple(reasons))

    def eta_seconds(self, plan, n_points):
        return 5.0 * max(1, int(n_points))       # a finite bias edge cuts the cycle into hundreds of pieces
