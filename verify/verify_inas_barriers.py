"""Checks of the InAs dots with calculated levels (compose kinds inas_inalas_inp and inas_inp_solved): level-solver
shells and energies, published band steps, height solver, composed materials, bit-identity of the older materials, drive
coverage, errors, notes.

Reference numbers: verify/data/inas_barrier_refs.json (separate finite-difference calculation, no simulator code) and
the In0.52Al0.48As/InP band steps of Vurgaftman, Meyer, Ram-Mohan, J. Appl. Phys. 89, 5815 (2001), p. 5856. The
criterion-6 digests of ingaasp_inp were recorded on the tree before the two materials were added.

Run: python verify/verify_inas_barriers.py   (exit 0 iff all pass)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from fsim_core import dot_levels, materials, turnstile as ts          # noqa: E402
from fsim_core.compose import engine, ensure_loaded                    # noqa: E402
from fsim_core.compose import registry as R                            # noqa: E402
from fsim_core.compose.solvers import SolverUnavailable                # noqa: E402

ensure_loaded()
RESULTS = []
T0 = time.time()
KINDS = {"inas_inalas_inp": ("InAlAs", 30.0), "inas_inp_solved": ("InP", 25.0)}    # kind -> (host, default base)
TS = "M-4 SET/turnstile"
H = ts.HBAR_MEV_NS
REFS = json.loads((ROOT / "verify" / "data" / "inas_barrier_refs.json").read_text(encoding="utf-8"))
SHELLS = ("D_e", "D_e2", "D_h", "D_h2")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def spec(mat, T, drive="electrical_pulsed", dp=None, structure="bulk_planar", mp=None):
    return {"schema": "fsim-composed/1", "T_K": T, "material": {"kind": mat, "params": dict(mp or {})},
            "structure": {"kind": structure, "params": {}}, "drive": {"kind": drive, "params": dict(dp or {})},
            "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"}


def raises(fn, *needles):
    """True when fn raises ValueError naming every needle."""
    try:
        fn()
    except ValueError as exc:
        return all(n in str(exc) for n in needles), str(exc)[:200]
    return False, "no error"


def film_levels(host, height, diameter, T):
    InP = materials.binary("InP")
    h = InP if host == "InP" else materials.AlInAs(0.48)
    return dot_levels.levels(dot_levels.DotSystem(materials.binary("InAs"), h, h, InP, T,
                                                  dot_levels.DotGeometry(height, 0.5 * diameter, strain_model="film")))


# 1. every reference row --------------------------------------------------------------------------------------
for row in REFS["rows"]:
    host, model, T = row["host"], row["strain_model"], row["T_K"]
    h, d = row["height_nm"], row["diameter_nm"]
    tag = f"1. {host} {model} {T:g} K h {h:.3f} d {d:g}"
    lv = dot_levels.inas_levels(host, h, d, T) if model == "island" else film_levels(host, h, d, T)
    p = ts.dot_params_from_levels(lv)
    got = {"V_e": lv.V_e, "V_h": lv.V_h, **dot_levels.shell_gaps(lv), "B_e": p.B_e, "B_h": p.B_h, "U_ee": p.U_ee,
           "U_hh": p.U_hh, "U_eh": p.U_eh, "l_e": lv.rms["e_r"], "l_h": lv.rms["h_r"]}
    bad = [f"{n} {v} vs {row[n]:.4g}" for n, v in got.items() if v is None or abs(v - row[n]) > 0.005 * abs(row[n])]
    check(f"{tag}: V, shells, B, U, l within 0.5 %", not bad, "; ".join(bad))
    if model == "island":
        hd, _lv = dot_levels.inas_design(host, d, T, REFS["target_nm"])
        check(f"{tag}: inas_design finds the height within 0.01 nm", abs(hd - h) <= 0.01, f"{hd:.4f} vs {h:.4f}")

# 2. published band steps between In0.52Al0.48As and InP (film strain) ----------------------------------------
al, inp = film_levels("InAlAs", 3.0, 30.0, 4.0), film_levels("InP", 3.0, 30.0, 4.0)
dVe, dVh = al.V_e - inp.V_e, al.V_h - inp.V_h
check("2. V_e(InAlAs) - V_e(InP) = +257 meV within 5 meV (V01 p. 5856)", abs(dVe - 257.0) <= 5.0, f"{dVe:.1f}")
check("2. V_h(InAlAs) - V_h(InP) = -155 meV within 5 meV (V01 p. 5856)", abs(dVh + 155.0) <= 5.0, f"{dVh:.1f}")

# 3. composed materials -----------------------------------------------------------------------------------------
for kind, (host, base) in KINDS.items():
    mat = R.get("material", kind)
    for T, width in ((77.0, 62.9), (150.0, 667.0), (300.0, 3868.0)):
        em = mat.build({}, T)
        s = em.solved
        target = 1239841.98 / 1550.0
        row = [r for r in REFS["rows"] if (r["host"], r["strain_model"], r["diameter_nm"], r["T_K"])
               == (host, "island", base, T)]
        ok = abs(em.E_X_meV - target) <= 1e-6 and em.lambda_nm == 1550.0
        ok = ok and all(abs(s.height_nm - r["height_nm"]) <= 0.01 for r in row)
        ok = ok and set(s.shells) == set(SHELLS) and all(v is not None and v > 0.0 for v in s.shells.values())
        fwhm = em.gamma_star_ns * H * 1e3
        check(f"3. {kind} at {T:g} K: E_X = target, height as the reference ({len(row)} row), shells complete, "
              f"linewidth {width:g} ueV within 0.5 %",
              ok and abs(fwhm - width) <= 0.005 * width, f"h {s.height_nm:.4f} nm, {fwhm:.1f} ueV")

# 4, 5. entered height and design temperature ----------------------------------------------------------------
for kind in KINDS:
    mat = R.get("material", kind)
    a = mat.build({}, 77.0)
    h = a.solved.height_nm
    b, c = mat.build({"height_nm": h}, 77.0), mat.build({"height_nm": h + 0.3}, 77.0)
    check(f"4. {kind}: the solved height, entered, gives back the target within 0.05 nm; 0.3 nm higher is redder",
          abs(b.lambda_nm - 1550.0) <= 0.05 and c.lambda_nm > b.lambda_nm and b.solved.height_nm == h
          and abs(b.E_X_meV - 1239841.98 / b.lambda_nm) < 0.05 and "entered" in b.solved.text,
          f"{b.lambda_nm:.3f} nm, {c.lambda_nm:.1f} nm")
    d = mat.build({"T_design_K": 77.0}, 300.0)
    check(f"5. {kind}: T_design_K = 77 at 300 K keeps the 77 K height and emits at a longer wavelength",
          d.solved.height_nm == h and d.lambda_nm > 1570.0 and abs(d.E_X_meV - 1239841.98 / d.lambda_nm) < 1e-6,
          f"h {d.solved.height_nm:.4f} nm, lambda {d.lambda_nm:.1f} nm")

# 6. the older materials are bit-identical to the tree before these two ----------------------------------------
OLD_FIELDS = ("E_X_meV", "lambda_nm", "n_host", "gamma0_ns", "k_nr_ns", "gamma_star_ns", "phonon", "delta_xx_meV",
              "gamma_xx_ratio", "fss_ueV", "transitions", "dipole", "dEdT_meV_K", "sigma_sd_ueV", "tau_sd_ns", "inputs")
BEFORE = {   # sha256[:16] of the EmitterModel fields (and y_as, strain, energies of a solved dot) at 4, 77, 300 K
    "cdse_znse": ("c6ea1145339b69b1", "4c97b779c72a2a65", "326d916647fef39d"),
    "cspbbr3_colloidal": ("4b6ea325dc6afd37", "b00eba5645eb8273", "c74ca69d71215c51"),
    "gaas_algaas_droplet": ("a88a746aaf663323", "843322db250b9c71", "44f68def5f077d01"),
    "gan_aln": ("1ba3fa46f94f59a8", "8d402cf101b30445", "25149e9e04618263"),
    "inas_gaas_sk": ("b670a007ecd7e80b", "f530ddeed8df7c33", "cf49d1658dcd1ccf"),
    "inas_ingaas_metamorphic_cband": ("db5ca6decb6e3fc7", "2caf58a5064ec18a", "0968c09ceafc20ea"),
    "inas_inp_cband": ("0d79681d01d600d8", "858439b072b8790c", "6dc97c982938d9f3"),
    "ingaas_gaas": ("bb1a254dafd32755", "73d82c5e4ca2a381", "a0f6e8749fdd9e0f"),
    "ingaasp_inp": ("6566c0c41b3be990", "0718c242746716ed", "e56ac2f900b70608"),
    "ingan_gan": ("72a65c407381eb24", "4d3487745a0e1f3c", "5ba6d23127ab4da5"),
    "inp_gainp_red": ("c9420d6052d5d090", "871db1ae1460fcb5", "08bf57b855ec983a"),
}


def digest(em):
    parts = []
    for n in OLD_FIELDS:
        v = getattr(em, n)
        if n == "transitions":
            v = sorted(v)
        if n == "inputs":
            v = sorted(v.items())
        parts.append(f"{n}={v!r}")
    s = em.solved
    if s is not None:
        parts += [f"y_as={s.y_as!r}", f"strain={s.strain!r}",
                  f"energies={sorted((n, float(v)) for n, v in s.energies.items())!r}"]
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:16]


changed = [f"{k}@{T:g}" for k, want in BEFORE.items() for T, w in zip((4.0, 77.0, 300.0), want)
           if digest(R.get("material", k).build({}, T)) != w]
check("6. the 11 older materials: EmitterModel (and solved dot) unchanged at 4, 77, 300 K",
      not changed and set(R.kinds("material")) == set(BEFORE) | set(KINDS), str(changed[:6]))


# 7. drive coverage ----------------------------------------------------------------------------------------------
def run(sp):
    """'valid' | 'invalid' | 'refused: ...'"""
    try:
        s = engine.evaluate_spec(sp)["scalars"]
    except (ValueError, SolverUnavailable) as exc:
        return "refused: " + str(exc)[:160]
    return "valid" if s["valid"] and math.isfinite(s["g2_0"]) else "invalid"


# electrical_one_way and electrical_one_hole are left out here: inas_inp_cband (no energies on file, no calculated
# shells) refuses them; both are run in open_cavity below
cases = [(d, {}, d) for d in R.kinds("drive") if d not in ("electrical_one_way", "electrical_one_hole")]
cases += [("above_band", {"cw": True}, "above_band[cw]"), ("p_shell", {"cw": True}, "p_shell[cw]")]
cases += [("electrical_pulsed", {"mechanism": TS, "bias_edge_ps": 0.0}, "turnstile")]
REF = {}   # (structure, label) -> result on inas_inp_cband, run only where a new kind is not simply valid (saves time)


def reference(st, drive, dp, label):
    if (st, label) not in REF:
        # inas_inp_cband has no energies on file, so its turnstile is the manual one
        REF[st, label] = run(spec("inas_inp_cband", 77.0, drive,
                                  {**dp, "turnstile_energies": "manual"} if label == "turnstile" else dp, st))
    return REF[st, label]


for kind in KINDS:
    for st in ("bulk_planar", "micropillar"):
        bad, n = [], 0
        for drive, dp, label in cases:
            got = run(spec(kind, 77.0, drive, dp, st))
            if got == "valid":
                n += 1
                continue
            ref = reference(st, drive, dp, label)
            if ref.startswith("refused"):
                continue
            n += 1
            if got.startswith("refused") or ref == "valid":
                bad.append(f"{label}: {got} (inas_inp_cband {ref})")
        check(f"7. {kind}, {st} at 77 K: runs with each drive that accepts inas_inp_cband",
              n >= 10 and not bad, f"{n} drives; " + "; ".join(bad)[:400])

TURN = {"mechanism": TS, "turnstile_protocol": "auto", "bias_edge_ps": 0.0, "line_filter": 1.0}
RUNS = {}
for kind in KINDS:
    height = R.get("material", kind).build({}, 77.0).solved.height_nm
    for label, sp in (("turnstile", spec(kind, 77.0, dp=TURN)),
                      ("one-way", spec(kind, 77.0, "electrical_one_way", structure="open_cavity")),
                      # the injector of the InP dot is flatter than the default 2.5 nm, whose electron level is too low
                      ("one-hole", spec(kind, 77.0, "electrical_one_hole", structure="open_cavity",
                                        dp={"injector_height_nm": 2.3} if kind == "inas_inp_solved" else None)),
                      ("resonant", spec(kind, 77.0, "resonant_pulse"))):
        try:
            s = RUNS[kind, label] = engine.evaluate_spec(sp)["scalars"]
        except (ValueError, SolverUnavailable) as exc:
            check(f"7. {kind}: {label} run at 77 K", False, str(exc)[:200])
            continue
        ok = s["valid"] and math.isfinite(s["g2_0"])
        if label == "one-hole":
            got = s["onehole"]["height_nm"]
            check(f"7. {kind}: electrical_one_hole in open_cavity at 77 K runs and reports the solved height",
                  ok and got == height, f"{got:.4f} vs {height:.4f} nm, g2 {s['g2_0']:.4g}")
        elif label == "one-way":
            got = s["oneway"]["height_nm"]
            ok = ok and got == height
            check(f"7. {kind}: electrical_one_way in open_cavity at 77 K runs and reports the solved height", ok,
                  f"{got:.4f} vs {height:.4f} nm, g2 {s['g2_0']:.4g}")
        elif label == "turnstile":
            check(f"7. {kind}: the composed turnstile runs at 77 K", ok, f"g2 {s['g2_0']:.4g}")

got = run(spec("inas_inp_cband", 77.0, "electrical_one_hole", structure="open_cavity"))
check("7. electrical_one_hole is refused for a material without calculated InAs shells (inas_inp_cband)",
      got.startswith("refused") and "calculated levels" in got, got)

# 8. error paths ---------------------------------------------------------------------------------------------
for kind, (host, base) in KINDS.items():
    mat = R.get("material", kind)
    ok, det = raises(lambda: mat.build({"lambda_nm": 310.0}, 77.0), f"no InAs/{host} design", f"base {base:g} nm",
                     "77 K", "310 nm", "height 1 to 12 nm")
    check(f"8. {kind}: an unreachable target is an error naming size, T, target and range", ok, det)
    for name, v in (("height_nm", -1.0), ("diameter_nm", 0.0), ("T_design_K", -1.0)):
        ok, det = raises(lambda: mat.build({name: v}, 77.0), name)
        check(f"8. {kind}: {name} = {v:g} is an error", ok, det)
ok, det = raises(lambda: dot_levels.inas_levels("GaAs", 4.0, 30.0, 77.0), "GaAs", "InP", "InAlAs")
check("8. an unknown host is an error naming the allowed ones", ok, det)

# 9. notes -----------------------------------------------------------------------------------------------------
for (kind, label), s in RUNS.items():
    text = R.get("material", kind).build({}, 77.0).solved.text
    n = "\n".join(s["notes"]).count(text)
    check(f"9. {kind}, {label}: the notes hold the sentence on the dot once, no InGaAsP sentence",
          bool(text) and n == 1 and not any("y_as = " in x for x in s["notes"]), f"{n} times")

dt = time.time() - T0
n, total = sum(RESULTS), len(RESULTS)
print(f"{n}/{total} inas_barriers checks passed ({dt:.0f} s)")
sys.exit(0 if n == total else 1)
