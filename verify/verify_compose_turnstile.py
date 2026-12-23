"""Checks of the turnstile drive of the composable engine (compose/turnstile_drive.py, spec set-turnstile-engine).

Reference values (verify/data/turnstile_engine_refs.json) come from an independently written code of the same physics;
the thinning test, the refusals and the flags come from the spec. The criterion-11 scalars were recorded on the tree
before the turnstile was wired in.

Run: python verify/verify_compose_turnstile.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import turnstile as ts                                  # noqa: E402
from fsim_core.compose import engine, ensure_loaded                    # noqa: E402
from fsim_core.compose import registry as R                            # noqa: E402
from fsim_core.compose.solvers import SolverUnavailable                # noqa: E402
from fsim_core.compose.spec import validate_spec                       # noqa: E402

ensure_loaded()
RESULTS = []
H = ts.HBAR_MEV_NS
REFS = json.loads((ROOT / "verify" / "data" / "turnstile_engine_refs.json").read_text(encoding="utf-8"))
TS = "M-4 SET/turnstile"

# criterion 11: recorded on the untouched tree before the turnstile wiring
BEFORE = json.loads(r"""{"specs": {
"m3": {
"schema": "fsim-composed/1", "T_K": 4.2, "material": {"kind": "inas_gaas_sk", "params": {}},
"structure": {"kind": "bulk_planar", "params": {}},
"drive": {"kind": "electrical_pulsed", "params": {"mechanism": "M-3 pulsed"}},
"setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"},
"cw_gated": {
"schema": "fsim-composed/1", "T_K": 4.2, "material": {"kind": "inas_gaas_sk", "params": {}},
"structure": {"kind": "bulk_planar", "params": {}},
"drive": {"kind": "electrical_cw", "params": {"mechanism": "M-4 SET/gated"}},
"setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"},
"above_band": {
"schema": "fsim-composed/1", "T_K": 4.2, "material": {"kind": "inas_gaas_sk", "params": {}},
"structure": {"kind": "bulk_planar", "params": {}}, "drive": {"kind": "above_band", "params": {}},
"setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"},
"resonant": {
"schema": "fsim-composed/1", "T_K": 4.2, "material": {"kind": "inas_gaas_sk", "params": {}},
"structure": {"kind": "bulk_planar", "params": {}}, "drive": {"kind": "resonant_pulse", "params": {}},
"setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"}
}, "scalars": {
"m3": {
"lambda_nm": 930.0, "F_P_eff": 0.0, "F_P_peak": 0.0, "beta": 1.0, "eta_out": 0.008941798941798942,
"eta_extract": 0.008941798941798942, "T_NA": 1.0, "eta_pol": 1.0, "eta_prep": 0.46428389198248055, "eta_rad": 1.0,
"eta_prep_x_eta_rad": 0.46428389198248055, "Z_phonon": 0.8891832115120344, "Z_filt": 1.0,
"gamma_star_ns": 0.9267531432776379, "Gamma_ns": 0.9523809523809523, "n_ph": 0.5013886110459529, "tau_ps": 1050.0,
"tau_1e_ps": 1050.0, "tau_purcell_ps": 1050.0, "linewidth_ueV": 1.2368685303809526, "detuning_ueV": 0.0,
"g2_0": 0.30327651239877523, "g2_raw": 0.30327651239877523, "hom_I": 0.28208642734264067,
"hom_V_raw": 0.21644403521355576, "hom_V_corr": 0.4048757252519885, "B_first_lens": 0.004483316151680743,
"B_lens": 0.004483316151680743, "B_fibre": 0.004483316151680743, "rate_detected_Hz": 89666.32303361486,
"tau_ratio": 1.0, "s_0_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"s_sat_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"coherent_fraction_invalid_reason": "only the cw resonant drive reports the coherently scattered fraction",
"hom_V": 0.21644403521355576, "solver": "lindblad_incoherent", "regime": "weak", "valid": true, "T_K": 4.2,
"tag_chain": "A", "laser_leak_used": 0.0, "jc_recommended": false, "L": 1.0},
"cw_gated": {
"lambda_nm": 930.0, "F_P_eff": 0.0, "F_P_peak": 0.0, "beta": 1.0, "eta_out": 0.008941798941798942,
"eta_extract": 0.008941798941798942, "T_NA": 1.0, "eta_pol": 1.0, "eta_rad": 1.0, "Z_phonon": 0.8891832115120344,
"Z_filt": 1.0, "gamma_star_ns": 0.9267531432776379, "Gamma_ns": 0.9523809523809523, "tau_ps": 1050.0,
"tau_1e_ps": 1050.0, "tau_purcell_ps": 1050.0, "linewidth_ueV": 1.2368685303809526, "detuning_ueV": 0.0, "g2_0": 0.0,
"g2_raw": 0.0, "hom_I_invalid_reason": "a cw stream has no per-pulse HOM overlap",
"B_first_lens_invalid_reason": "continuous drive: brightness per pulse undefined (see rate_detected_Hz)",
"B_lens_invalid_reason": "continuous drive: brightness per pulse undefined (see rate_detected_Hz)",
"B_fibre_invalid_reason": "continuous drive: brightness per pulse undefined (see rate_detected_Hz)",
"rate_detected_Hz": 709666.5826824557, "tau_ratio": 1.0,
"s_0_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"s_sat_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"coherent_fraction_invalid_reason": "only the cw resonant drive reports the coherently scattered fraction",
"solver": "rate", "regime": "weak", "valid": true, "T_K": 4.2, "tag_chain": "A", "laser_leak_used": 0.0,
"jc_recommended": false, "L": 1.0, "flux_ns": 0.31746031746031744},
"above_band": {
"lambda_nm": 930.0, "F_P_eff": 0.0, "F_P_peak": 0.0, "beta": 1.0, "eta_out": 0.008941798941798942,
"eta_extract": 0.008941798941798942, "T_NA": 1.0, "eta_pol": 1.0, "eta_prep": 0.6321205588285577, "eta_rad": 1.0,
"eta_prep_x_eta_rad": 0.6321205588285577, "Z_phonon": 0.8891832115120344, "Z_filt": 1.0,
"gamma_star_ns": 0.9267531432776379, "Gamma_ns": 0.9523809523809523, "n_ph": 0.6322019690827272, "tau_ps": 1050.0,
"tau_1e_ps": 1050.0, "tau_purcell_ps": 1050.0, "linewidth_ueV": 1.2368685303809526, "detuning_ueV": 0.0,
"g2_0": 0.0004213489720574607, "g2_raw": 0.0004213489720574607, "hom_I": 0.3894837723104339,
"hom_V_raw": 0.3893197328411996, "hom_V_corr": 0.38964795007366176, "B_first_lens": 0.005653022898147137,
"B_lens": 0.005653022898147137, "B_fibre": 0.005653022898147137, "rate_detected_Hz": 113060.45796294275,
"tau_ratio": 1.0, "s_0_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"s_sat_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"coherent_fraction_invalid_reason": "only the cw resonant drive reports the coherently scattered fraction",
"hom_V": 0.3893197328411996, "solver": "lindblad_incoherent", "regime": "weak", "valid": true, "T_K": 4.2,
"tag_chain": "A", "laser_leak_used": 0.0, "jc_recommended": false, "L": 1.0},
"resonant": {
"lambda_nm": 930.0, "F_P_eff": 0.0, "F_P_peak": 0.0, "beta": 1.0, "eta_out": 0.008941798941798942,
"eta_extract": 0.008941798941798942, "T_NA": 1.0, "eta_pol": 1.0, "eta_prep": 0.9993909970178477, "eta_rad": 1.0,
"eta_prep_x_eta_rad": 0.9993909970178477, "inversion": 1.0000147933026515, "Z_phonon": 0.8891832115120344,
"Z_filt": 1.0, "gamma_star_ns": 0.9267531432776379, "Gamma_ns": 0.9523809523809523, "n_ph": 1.0000012766814483,
"tau_ps": 1050.0, "tau_1e_ps": 1050.0, "tau_purcell_ps": 1050.0, "linewidth_ueV": 1.2368685303809526,
"detuning_ueV": 0.0, "g2_0": 0.0012478777441639998, "g2_raw": 0.0012478777441639998, "hom_I": 0.4002165206167183,
"hom_V_raw": 0.39971772176777637, "hom_V_corr": 0.400716565901024, "B_first_lens": 0.008941810357627766,
"B_lens": 0.008941810357627766, "B_fibre": 0.008941810357627766, "rate_detected_Hz": 178836.20715255532,
"tau_ratio": 1.0, "s_0_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"s_sat_invalid_reason": "saturation parameters exist only for the cw resonant drive",
"coherent_fraction_invalid_reason": "only the cw resonant drive reports the coherently scattered fraction",
"hom_V": 0.39971772176777637, "solver": "lindblad", "regime": "weak", "valid": true, "T_K": 4.2, "tag_chain": "A",
"laser_leak_used": 0.0, "jc_recommended": false, "L": 1.0, "P_X_end": 0.9863772162182616}
}}
""")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def spec(mat="inas_gaas_sk", T=4.2, drive=None, mp=None, structure="bulk_planar", sp=None, setup=None, solver="auto",
         edge=0.0):
    """edge: bias_edge_ps (0 keeps the run fast; None = the registry default, used by criteria 10 and 12)."""
    drive = {**({} if edge is None else {"bias_edge_ps": edge}), **(drive or {})}
    return {"schema": "fsim-composed/1", "T_K": T,
            "material": {"kind": mat, "params": dict(mp or {})},
            "structure": {"kind": structure, "params": dict(sp or {})},
            "drive": {"kind": "electrical_pulsed", "params": {"mechanism": TS, **drive}},
            "setup": {"kind": "lens_fibre_det", "params": dict(setup or {})}, "solver": solver}


def ref_spec(name, drive=None):
    r = REFS[name]
    mat = "inas_gaas_sk" if name.startswith("InAs") else "gan_aln"
    mp = {"tau_bare_ns": 1.0, "a_ac_ns_per_K": 0.0, "gamma_star_4K_ns": r["fwhm_meV"] / H, "E_b_meV": r["E_b_meV"]}
    dp = {"bias_edge_ps": 0.0}
    if "x0" in r:
        dp.update(turnstile_protocol="two_terminal", Gamma_e_ns=r["Gamma_e"], Gamma_h_ns=r["Gamma_h"], x0_meV=r["x0"],
                  y0_meV=r["y0"], dV_meV=r["dV"], lever_arm=r["lever"], t1_ns=r["t1"], t2_ns=r["t2"])
    return spec(mat, r["T_K"], {**dp, **(drive or {})}, mp)


def run(s):
    return engine.evaluate_spec(s)["scalars"]


# ---- 1, 2, 3: the independent reference rows
ROWS = {}
for name, r in REFS.items():
    sc = ROWS[name] = run(ref_spec(name))
    x = sc["turnstile"]
    keys = [("g2f", x["g2_filtered"]), ("g2all", x["g2_all"]), ("NX", x["n_emitted_X"]), ("det", x["n_detected"])]
    if "N_all" in r:
        keys += [("N_all", x["n_all"]), ("F_counted", sc["F_dot"] if "F_dot" in sc else 1.0 + x["n_all"] * (x["g2_all"] - 1.0))]
    worst = max(keys, key=lambda kv: rel(kv[1], r[kv[0]]))
    num = "1" if "x0" not in r else "3"
    check(f"{num}. {name}: {', '.join(k for k, _ in keys)} agree with the independent code to 1 %",
          all(rel(v, r[k]) <= 0.01 for k, v in keys), f"worst {worst[0]} {rel(worst[1], r[worst[0]]):.1e}")
    if "x0" not in r:
        p3, p = x["phases"], r["times_ns"]
        got = [x["Gamma_e"], x["Gamma_h"], p3[1]["x_meV"], p3[0]["x_meV"], p3[2]["x_meV"], p3[2]["y_meV"]] + [q["dt_ns"] for q in p3]
        want = [r["Gamma_e"], r["Gamma_h"], r["x_seed"], r["x_hold"], r["x_hold"], r["y_hold"]] + list(p)
        check(f"1. {name}: recipe rates, biases and times agree to 1e-6", len(p3) == 3 and all(rel(a, b) <= 1e-6 for a, b in zip(got, want)),
              f"worst {max(rel(a, b) for a, b in zip(got, want)):.1e}")
    if "poisson_g2f" in r:
        q = x["poisson"]
        check(f"2. {name}: matched Poisson reference (g2 2 %, X photons 0.1 %)",
              q is not None and rel(q["g2_filtered"], r["poisson_g2f"]) <= 0.02 and rel(q["n_emitted_X"], r["poisson_NX"]) <= 0.001,
              "none" if q is None else f"g2 {rel(q['g2_filtered'], r['poisson_g2f']):.1e}, NX {rel(q['n_emitted_X'], r['poisson_NX']):.1e}")

# F_dot observable = the counted Fano factor (evaluated from the engine context, not from the scalars)
sp_ = engine._as_spec(ref_spec("InAs_4K"))
en_ = engine._entries(sp_)
va_ = engine._central_values(engine._leaves(sp_, en_))
ctx = engine._run_point(en_, va_, 4.0, "auto")
fd = engine.obs_mod.get_observable("F_dot").compute(ctx, "intrinsic")
check("1. the F_dot observable of a turnstile run is the counted Fano factor of InAs_4K (1 %)", rel(fd, REFS["InAs_4K"]["F_counted"]) <= 0.01, f"{fd:.4f}")

# ---- 4: no filter
x = run(ref_spec("GaN_200K", {"line_filter": 0.0}))
t = x["turnstile"]
check("4. line_filter = 0: g2_0 = g2_all and n_ph = photons on all lines",
      x["g2_0"] == t["g2_all"] and x["n_ph"] == t["n_all"] == sum(t["n_by_line"].values()) and rel(x["g2_0"], REFS["GaN_200K"]["g2all"]) <= 0.01,
      f"g2 {x['g2_0']:.5f}, n {x['n_ph']:.4f}")

# ---- 5: k_nr is pure thinning (module level)
T5, off = 77.0, dict(ts.GAN_ALN.line_offsets)
a = replace(ts.GAN_ALN, Gamma_r=1.0, k_nr=1.0, line_offsets=off)
b = replace(ts.GAN_ALN, Gamma_r=2.0, line_offsets=off)
res5 = ts.Reservoirs(0.2, 2.0)
ph5 = ts.seed_and_hold(b, T5, -4.6, -128.0, -37.5, 3.0, 20.0, 7.0)
oa = ts.turnstile_cycle(a, res5, ph5, T5, 1.7, hom=True)
ob = ts.turnstile_cycle(b, res5, ph5, T5, 1.7, hom=True)
d_g2 = max(abs(oa[k] - ob[k]) for k in ("g2_filtered", "g2_all"))
d_n = max([abs(2 * oa[k] - ob[k]) for k in ("n_emitted", "n_detected")]
          + [abs(2 * oa["n_by_line"][l] - ob["n_by_line"][l]) for l in ts.LINES])
check("5. thinning: (Gamma_r 1, k_nr 1) against (Gamma_r 2, k_nr 0): same g2 (1e-9), photon numbers halved (1e-9)",
      d_g2 <= 1e-9 and d_n <= 1e-9 and ob["n_detected"] > 0.05, f"dg2 {d_g2:.1e}, dn {d_n:.1e}")

# ---- 6: solver selection
check("6. auto picks the turnstile solver", ROWS["InAs_4K"]["solver"] == "turnstile")
for s_ in ("rate", "lindblad_incoherent", "jc"):
    try:
        run(spec(solver=s_))
        msg = ""
    except SolverUnavailable as e:
        msg = str(e)
    check(f"6. solver {s_!r} refuses the turnstile plan and names the turnstile solver", "turnstile" in msg and s_ in msg, msg[:120])
st = run(spec(structure="phc_cavity", drive={"Gamma_e_ns": 0.2, "Gamma_h_ns": 2.0}))
check("6. a strong-coupling cavity does not route the turnstile to jc", st["regime"] == "strong" and st["solver"] == "turnstile",
      f"regime {st['regime']}, solver {st['solver']}")

# ---- 7: temperature dependence (the old 1 ns Poisson pump gave the same g2 at every temperature)
g20, g200 = ROWS["InAs_20K"]["g2_0"], ROWS["GaN_200K"]["g2_0"]
check("7. g2_0 differs between the 20 K and the 200 K reference rows", rel(g200, g20) > 0.1, f"{g20:.4g} vs {g200:.4g}")
g20, g200 = run(spec(T=20.0))["g2_0"], run(spec(T=200.0))["g2_0"]
check("7. one and the same device (default InAs/GaAs) gives a different g2_0 at 20 K and 200 K", rel(g200, g20) > 0.1,
      f"{g20:.4g} vs {g200:.4g}")

# ---- 8: linewidth guard
x = run(spec("gan_aln", 300.0))
why = " ".join(x["invalid_reasons"])
check("8. GaN/AlN 300 K with the default linear dephasing model is flagged invalid, naming both widths and the settings",
      not x["valid"] and "material.gamma_T_model" in why and "material.b_LO_meV" in why and "linewidth" in why
      and f"{ts.linewidth_meV('GaN/AlN', 300.0):.3g} meV" in why and math.isfinite(x["g2_0"]), why[:160])
x = run(spec("gan_aln", 300.0, mp={"gamma_star_4K_ns": ts.linewidth_meV("GaN/AlN", 300.0) / H, "a_ac_ns_per_K": 0.0}))
check("8. the same with the curve width entered is valid", x["valid"], str(x["invalid_reasons"])[:120])


# ---- 9: refusals and flags
def refused(name, s, *words):
    try:
        run(s)
        msg = ""
    except ValueError as e:
        msg = str(e)
    check(f"9. refused: {name}", all(w in msg for w in words), msg[:140] or "no refusal")


refused("hbar Gamma >= min(kT, U_min)", spec(drive={"Gamma_h_ns": 1000.0}), "Gamma_h_ns", "sequential")
refused("U_eh <= 0", spec(drive={"turnstile_energies": "manual", "U_eh_meV": 0.0}), "U_eh_meV")
refused("a charging energy <= 0", spec(drive={"turnstile_energies": "manual", "U_ee_meV": 0.0}), "U_ee_meV")
for proto in ("seed_hold", "two_terminal"):
    refused(f"{proto} with a zero tunnel rate", spec(drive={"turnstile_protocol": proto, "Gamma_e_ns": 0.2}), "Gamma_h_ns")
refused("a material without charging energies", spec("inp_gainp_red"), "no charging energies", "manual")


def flagged(name, word, s):
    x = run(s)
    hit = [n for n in x["notes"] + x["invalid_reasons"] if word in n]
    check(f"9. flagged: {name}", bool(hit), hit[0][:110] if hit else "no note")


flagged("thermally seeded regime", "thermally seeded", spec(T=20.0))
flagged("X photons below 0.25", "outside 0.25 to 0.5 (low yield)", spec(T=20.0))
flagged("X photons above 0.5", "outside 0.25 to 0.5 (reload", ref_spec("InAs_4K"))
flagged("bias edge longer than a third of the shortest phase", "bias edge", spec(drive={"bias_edge_ps": 1000.0}))
flagged("over-barrier estimate above 0.1", "eps_th", spec(T=200.0, drive={"turnstile_energies": "manual", "B_e_meV": 30.0}))
flagged("linewidth above the nearest line offset", "cannot separate the lines", spec("gan_aln", 300.0))
flagged("GaN energies are estimates", "[E]/[DR] energies", spec("gan_aln", 4.0))
flagged("manual energies", "[E]/[DR] energies", spec(drive={"turnstile_energies": "manual"}))
flagged("HOM ceiling below 1e-2", "no drive can raise it", spec("gan_aln", 300.0))
flagged("one Purcell factor for all lines", "same Purcell factor", spec(structure="micropillar"))
flagged("two filters", "two filters", spec(setup={"filter_width_meV": 1.0}))
plain = run(spec(edge=None))
check("9. InAs/GaAs preset at 4.2 K carries no [E]/[DR], regime, filter or Purcell note",
      not any(w in n for n in plain["notes"] for w in ("[E]/[DR] energies", "thermally seeded", "two filters", "same Purcell factor")))

# ---- 10: an old saved spec
old = spec(drive={"eps_cycle": 0.01, "radius_nm": 20.0, "R_T_ohm": 1e6, "T_junction_K": 4.0, "f_rep_MHz": 80.0}, edge=None)
v = validate_spec(old)
warned = {i["path"] for i in v["issues"] if i["level"] == "warning"}
x = run(old)
check("10. an old turnstile spec (eps_cycle, radius_nm, R_T_ohm, T_junction_K, f_rep_MHz) loads with warnings, no error",
      v["ok"] and {f"drive.params.{n}" for n in ("eps_cycle", "radius_nm", "R_T_ohm", "T_junction_K")} <= warned
      and x["solver"] == "turnstile" and x["g2_0"] == plain["g2_0"], f"warned {sorted(warned)}")

# ---- 11: every other plan is unchanged (scalars recorded before the change)
for name, s in BEFORE["specs"].items():
    got, want = run(s), BEFORE["scalars"][name]
    diff = [k for k, w in want.items()
            if not (math.isclose(got.get(k, math.nan), w, rel_tol=1e-12, abs_tol=0.0) if isinstance(w, float) else got.get(k) == w)]
    check(f"11. {name}: {len(want)} scalars unchanged from before the turnstile wiring", not diff and "turnstile" not in got,
          ", ".join(f"{k}: {got.get(k)!r} != {want[k]!r}" for k in diff)[:200])

# ---- 12: default runs
for mat in ("inas_gaas_sk", "gan_aln"):
    for T in (4.0, 77.0, 300.0):
        t0 = time.time()
        x = run(spec(mat, T, edge=None))
        dt = time.time() - t0
        try:
            json.dumps(x)
            json.dumps(x["turnstile"], allow_nan=False)
            ok = True
        except (TypeError, ValueError):
            ok = False
        check(f"12. default {mat} at {T:g} K completes and its scalars serialise", ok and x["solver"] == "turnstile",
              f"{dt:.2f} s wall, g2 {x['g2_0']:.4g}, valid {x['valid']}")

n_ok = sum(RESULTS)
print(f"{n_ok}/{len(RESULTS)} compose turnstile checks passed")
sys.exit(0 if n_ok == len(RESULTS) else 1)
