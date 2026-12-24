"""Checks of the InGaAsP/InP dot material (compose kind ingaasp_inp; InGaAsP, not InAs): alloy gap, composition solver,
level-solver energies, composed turnstile, linewidth law, bit-identity of the other materials, drive coverage, errors.

Reference numbers: verify/data/ingaasp_inp_refs.json (computed outside this code; turnstile cycles from a separate
master-equation solver) and the Madelung handbook gap formula quoted there. The criterion-5 digests were recorded on
the tree before the material was added.

Run: python verify/verify_ingaasp_inp.py   (exit 0 iff all pass)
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
KIND = "ingaasp_inp"
TS = "M-4 SET/turnstile"
H = ts.HBAR_MEV_NS
REFS = json.loads((ROOT / "verify" / "data" / "ingaasp_inp_refs.json").read_text(encoding="utf-8"))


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
        return all(n in str(exc) for n in needles), str(exc)[:160]
    return False, "no error"


# 1. lattice-matched 300 K gap -------------------------------------------------------------------
tol = REFS["gap_300K_handbook"]["tolerance_eV"]
for y in (0.25, 0.5, 0.75, 0.9, 1.0):
    got = materials.bandgap(materials.InGaAsP(0.468 * y, y), 300.0)
    ref = 1.344 - 0.738 * y + 0.138 * y * y
    check(f"1. InGaAsP lattice-matched gap at 300 K, y = {y}: handbook within 10 meV", abs(got - ref) <= tol,
          f"{got:.4f} vs {ref:.4f} eV")

# 2. composition and energies, all reference rows ---------------------------------------------------
for row in REFS["rows"]:
    T, x, h, d = row["T_K"], row["x_ga"], float(row["height_nm"]), float(row["diameter_nm"])
    tag = f"2. {T:g} K x_ga {x} h {h:g} d {d:g}"
    if row["y_as"] is None:
        ok, det = raises(lambda: dot_levels.ingaasp_design(x, h, d, T, row["target_nm"]),
                         "no InGaAsP/InP design", "longest reachable wavelength", f"{h:g} nm", f"{T:g} K", "1550")
        check(f"{tag}: no design, error names size, T, target and reachable wavelength", ok, det)
        continue
    try:
        y, lv = dot_levels.ingaasp_design(x, h, d, T, row["target_nm"])
        p = ts.dot_params_from_levels(lv)
    except ValueError as exc:
        check(tag, False, str(exc)[:200])
        continue
    got = {n: getattr(p, n) for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}
    got.update(l_xy=lv.l_xy_nm, l_z=lv.l_z_nm)
    bad = [f"{n} {v:.4g} vs {row[n]:.4g}" for n, v in got.items() if abs(v - row[n]) > 0.01 * abs(row[n])]
    if abs(y - row["y_as"]) > 0.002:
        bad.insert(0, f"y_as {y:.5f} vs {row['y_as']:.5f}")
    check(f"{tag}: y_as within 0.002, U, D, B, l_xy, l_z within 1 %", not bad, "; ".join(bad))

# 3. composed turnstile ------------------------------------------------------------------------------
TURN = {"mechanism": TS, "turnstile_protocol": "auto", "bias_edge_ps": 0.0, "line_filter": 1.0}
for row in (r for r in REFS["rows"] if "turnstile" in r):
    ref = row["turnstile"]
    mp = {"x_ga": row["x_ga"], "height_nm": row["height_nm"], "diameter_nm": row["diameter_nm"], "dE_Xminus_meV": -0.6}
    tag = f"3. {row['T_K']:g} K x_ga {row['x_ga']} h {row['height_nm']} d {row['diameter_nm']}"
    try:
        s = engine.evaluate_spec(spec(KIND, row["T_K"], dp=TURN, mp=mp))["scalars"]
        t = s["turnstile"]
    except (ValueError, SolverUnavailable) as exc:
        check(tag, False, str(exc)[:200])
        continue
    got = {"g2": t["g2_filtered"], "g2all": t["g2_all"], "NX": t["n_emitted_X"]}
    bad = [f"{n} {v:.5g} vs {ref[n]:.5g}" for n, v in got.items() if abs(v - ref[n]) > 0.05 * abs(ref[n])]
    notes = " | ".join(s["notes"])
    noted = "InGaAsP, not InAs" in notes and "y_as = " in notes and "[E]/[DR] energies" in notes
    check(f"{tag}: composed g2, g2_all, N_X within 5 %; notes give y_as, energies, [E]/[DR]", not bad and noted,
          "; ".join(bad) or (f"g2 {got['g2']:.4g} (ref {ref['g2']:.4g}), NX {got['NX']:.4g}" if noted else notes[:300]))

# 4. linewidth -----------------------------------------------------------------------------------------
mat = R.get("material", KIND)
for T, ref in ((77.0, 62.9), (150.0, 667.0), (300.0, 3868.0)):
    fn = ts.linewidth_meV("InGaAsP/InP", T) * 1e3
    comp = mat.build({}, T).gamma_star_ns * H * 1e3
    check(f"4. linewidth at {T:g} K = {ref:g} ueV within 0.5 %, function and composed gamma*",
          abs(fn - ref) <= 0.005 * ref and abs(comp - ref) <= 0.005 * ref, f"function {fn:.1f}, composed {comp:.1f}")

# 5. every other material is bit-identical to the tree before this one -----------------------------------
OLD_FIELDS = ("E_X_meV", "lambda_nm", "n_host", "gamma0_ns", "k_nr_ns", "gamma_star_ns", "phonon", "delta_xx_meV",
              "gamma_xx_ratio", "fss_ueV", "transitions", "dipole", "dEdT_meV_K", "sigma_sd_ueV", "tau_sd_ns", "inputs")
BEFORE = {   # sha256[:16] of the old EmitterModel fields at 4, 77, 300 K
    "cdse_znse": ("c6ea1145339b69b1", "4c97b779c72a2a65", "326d916647fef39d"),
    "cspbbr3_colloidal": ("4b6ea325dc6afd37", "b00eba5645eb8273", "c74ca69d71215c51"),
    "gaas_algaas_droplet": ("a88a746aaf663323", "843322db250b9c71", "44f68def5f077d01"),
    "gan_aln": ("1ba3fa46f94f59a8", "8d402cf101b30445", "25149e9e04618263"),
    "inas_gaas_sk": ("b670a007ecd7e80b", "f530ddeed8df7c33", "cf49d1658dcd1ccf"),
    "inas_ingaas_metamorphic_cband": ("db5ca6decb6e3fc7", "2caf58a5064ec18a", "0968c09ceafc20ea"),
    "inas_inp_cband": ("0d79681d01d600d8", "858439b072b8790c", "6dc97c982938d9f3"),
    "ingaas_gaas": ("bb1a254dafd32755", "73d82c5e4ca2a381", "a0f6e8749fdd9e0f"),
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
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:16]


changed, extra = [], []
for k, want in BEFORE.items():
    for T, w in zip((4.0, 77.0, 300.0), want):
        em = R.get("material", k).build({}, T)
        if digest(em) != w:
            changed.append(f"{k}@{T:g}")
        if em.solved is not None:
            extra.append(k)
# the two solved InAs dots are newer (verify_inas_barriers.py)
NEWER = {"inas_inalas_inp", "inas_inp_solved"}
check("5. the 10 other materials: EmitterModel unchanged at 4, 77, 300 K and carries no solved dot",
      not changed and not extra and set(R.kinds("material")) == set(BEFORE) | {KIND} | NEWER, str(changed[:6] + extra[:3]))


# 6. drive coverage ----------------------------------------------------------------------------------------
def run(sp):
    """'valid' | 'invalid' | 'refused: ...'"""
    try:
        s = engine.evaluate_spec(sp)["scalars"]
    except (ValueError, SolverUnavailable) as exc:
        return "refused: " + str(exc)[:160]
    return "valid" if s["valid"] and math.isfinite(s["g2_0"]) else "invalid"


cases = [(d, {}, d) for d in R.kinds("drive")]
cases += [("above_band", {"cw": True}, "above_band[cw]"), ("p_shell", {"cw": True}, "p_shell[cw]")]
cases += [("electrical_pulsed", {"mechanism": TS, "bias_edge_ps": 0.0}, "turnstile")]
for st in ("bulk_planar", "micropillar"):
    bad, n = [], 0
    for drive, dp, label in cases:
        # inas_inp_cband has no energies on file, so its turnstile is the manual one
        ref = run(spec("inas_inp_cband", 77.0, drive, {**dp, "turnstile_energies": "manual"} if label == "turnstile" else dp, st))
        if ref.startswith("refused"):
            continue
        n += 1
        got = run(spec(KIND, 77.0, drive, dp, st))
        if got.startswith("refused") or (ref == "valid" and got != "valid"):
            bad.append(f"{label}: {got} (inas_inp_cband {ref})")
    check(f"6. {st} at 77 K: runs with each of the {n} drives that accept inas_inp_cband", n >= 10 and not bad, "; ".join(bad)[:400])

for mat_kind in (KIND, "inas_inp_cband"):
    got = run(spec(mat_kind, 77.0, "electrical_one_hole", structure="open_cavity"))
    check(f"6. electrical_one_hole is refused for {mat_kind} (no calculated InAs shells)",
          got.startswith("refused") and "calculated levels" in got, got)

# 7. error paths -----------------------------------------------------------------------------------------------
for x in (-0.01, 0.48):
    ok, det = raises(lambda: mat.build({"x_ga": x}, 77.0), "x_ga")
    check(f"7. x_ga = {x} is an error", ok, det)
ok, det = raises(lambda: mat.build({"height_nm": 2.5, "x_ga": 0.0}, 77.0), "no InGaAsP/InP design", "longest reachable")
check("7. no design (h 2.5 nm, 77 K): the composed material raises", ok, det)
# a small dot binds no p shell; 1550 nm is out of its reach, so it is solved for 1100 nm
_y, narrow = dot_levels.ingaasp_design(0.0, 4.0, 5.0, 77.0, 1100.0)
ok, det = raises(lambda: ts.dot_params_from_levels(narrow), "p shell")
check("7. small dot (h 4, d 5 nm): dot_params_from_levels raises for the unbound p shell",
      not (narrow.p_bound_e and narrow.p_bound_h) and ok, det)
nm = {"x_ga": 0.0, "height_nm": 4.0, "diameter_nm": 5.0, "lambda_nm": 1100.0}
ok, det = raises(lambda: engine.evaluate_spec(spec(KIND, 77.0, dp=TURN, mp=nm)), "p shell")
check("7. small dot: the composed turnstile raises for the unbound p shell", ok, det)
check("7. small dot: a drive that needs no shells still runs",
      run(spec(KIND, 77.0, "resonant_pulse", mp=nm)) == "valid")

# material parameters: design temperature and pinned lengths ------------------------------------------------------
a, b = mat.build({}, 300.0), mat.build({"T_design_K": 77.0}, 300.0)
y77 = mat.build({}, 77.0).solved.y_as
check("T_design_K: composition of the design temperature, wavelength shifts at the run temperature",
      b.solved.y_as == y77 and b.lambda_nm > a.lambda_nm + 20.0 and abs(b.E_X_meV - 1239841.98 / b.lambda_nm) < 1e-6,
      f"y {b.solved.y_as:.4f}, lambda {b.lambda_nm:.1f} nm")
c = mat.build({"l_xy_nm": 4.0, "l_z_nm": 1.5}, 300.0)
check("l_xy_nm / l_z_nm > 0 pin the confinement lengths, 0 takes the level solver",
      (c.phonon.l_xy_nm, c.phonon.l_z_nm) == (4.0, 1.5) and c.solved == a.solved and a.phonon.l_xy_nm > 5.0)

# notes and linewidth validity check -------------------------------------------------------------------------------
_notes = [x for x in engine.evaluate_spec(spec(KIND, 77.0, "resonant_pulse"))["scalars"]["notes"] if "y_as = " in x]
check("a non-turnstile run notes the solved composition and strain once",
      len(_notes) == 1 and f"y_as = {y77:.4f}" in _notes[0] and "strain" in _notes[0], str(_notes)[:160])
_ts = {"mechanism": TS}
_wide = engine.evaluate_spec(spec(KIND, 300.0, dp=_ts))
_thin = engine.evaluate_spec(spec(KIND, 300.0, dp=_ts, mp={"gamma_T_model": "linear"}))
check("300 K turnstile: the linear width model (far too narrow) is flagged, the default lo_phonon width is not",
      "InGaAsP/InP linewidth curve" in json.dumps(_thin) and "InGaAsP/InP linewidth curve" not in json.dumps(_wide))

dt = time.time() - T0
n, total = sum(RESULTS), len(RESULTS)
print(f"{n}/{total} ingaasp_inp checks passed ({dt:.0f} s)")
sys.exit(0 if n == total else 1)
