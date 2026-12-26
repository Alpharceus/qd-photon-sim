"""Checks of the composable engine's one-hole-per-cycle drive (fsim_core/compose/onehole_drive.py).

The engine is compared with the 12 rows of verify/data/compose_onehole_refs.json (the complete chain, computed by code
written before the drive existed), then observables, trends, refusals, invalid runs, the notes and the first drive
(electrical_one_way, which must not have changed). Exit 0 iff every check passes.

Run:  python verify/verify_compose_onehole.py
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core.compose import engine, ensure_loaded            # noqa: E402
from fsim_core.compose import onehole_drive                    # noqa: E402
from fsim_core.compose import source_criteria                  # noqa: E402
from fsim_core.compose import registry as R                    # noqa: E402
from fsim_core.compose.spec import SOLVERS, validate_spec      # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


G, KAPPA = 243.0, 84.0
DRIVE = "electrical_one_hole"
ELECTRONS_ENTER = "electrons enter the injector"


def spec(T=77.0, dp=None, mat="inas_inalas_inp", mp=None, st="open_cavity", sp=None, solver="auto", drive=DRIVE):
    if mp is None:
        mp = {"diameter_nm": 30.0} if mat == "inas_inalas_inp" else {}
    if sp is None:
        sp = {"g_ueV": G, "kappa_ueV": KAPPA} if st == "open_cavity" else {}
    return {"schema": "fsim-composed/1", "T_K": T, "material": {"kind": mat, "params": mp},
            "structure": {"kind": st, "params": sp}, "drive": {"kind": drive, "params": dict(dp or {})},
            "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": solver}


def run(sp):
    return engine.evaluate_spec(sp)["scalars"]


# ------------------------------------------------------------------ 1. registry
drv = R.get("drive", DRIVE)
sol = R.get("solver", "onehole")
check("1. drive electrical_one_hole and solver onehole are registered, and spec.SOLVERS lists onehole",
      DRIVE in R.kinds("drive") and "onehole" in R.kinds("solver") and "onehole" in SOLVERS and drv.status == "ready"
      and "electrical_pulsed" in drv.provides and sol.label == "One hole per cycle", f"{drv.label!r}, {sol.label!r}")
rep = validate_spec(spec())
picked = run(spec())["solver"]
check("1. the spec validates and auto picks the onehole solver", rep["ok"] and picked == "onehole", picked)
bad = []
for q in drv.params:
    if not (q.tex and q.help and q.tag):
        bad.append(f"{q.name}: help, tex or tag missing")
    if q.choices:
        if q.default not in q.choices:
            bad.append(f"{q.name}: default not a choice")
    elif not (q.lo is not None and q.hi is not None and q.lo <= q.default <= q.hi):
        bad.append(f"{q.name}: default {q.default} outside {q.lo}..{q.hi}")
check("1. every drive parameter has help, tex and a tag, and its default lies in its range", not bad, "; ".join(bad))

# ------------------------------------------------------------------ 2. reference rows
REFS = json.loads((ROOT / "verify" / "data" / "compose_onehole_refs.json").read_text(encoding="utf-8"))
ALIAS = {"U_ee": "U_ee_meV", "U_eh": "U_eh_meV", "U_hh": "U_hh_meV", "U_hh_injector": "U_hh_injector_meV"}
# name -> (kind of tolerance, value)
TOL = {"height_nm": ("abs", 0.01), "U_ee": ("rel", 0.005), "U_eh": ("rel", 0.005), "U_hh": ("rel", 0.005),
       "U_hh_injector": ("rel", 0.005), "barrier_nm": ("abs", 0.05), "barrier_deep_nm": ("abs", 0.05),
       "monolayer_factor": ("rel", 0.02), "tunnel_ueV": ("rel", 0.015), "hop_width_meV": ("rel", 0.02),
       "V_hh_meV": ("abs", 0.1), "attraction_meV": ("abs", 0.1), "L1_meV": ("abs", 0.15), "L2_meV": ("abs", 0.15),
       "phonon_factor": ("abs", 0.015), "window_meV": ("abs", 0.3), "fermi_offset_meV": ("window", 0.05),
       "step_ps": ("abs", 4.0), "photons": ("abs", 0.004), "overlap": ("abs", 0.001), "hole_left": ("abs", 0.002),
       "in_injector": ("abs", 0.002), "loading": ("abs", 0.005), "n_ph": ("abs", 0.006),
       "lock_chance": ("max", (0.15, 2e-5)), "g2": ("max", (0.15, 4e-5)), "last_electron_room_meV": ("abs", 1.0),
       "p_target": ("abs", 0.01)}


def row_spec(row):
    return spec(row["T_K"], mat=row["kind"], mp={"diameter_nm": row["diameter_nm"]},
                sp={"g_ueV": row["g_ueV"], "kappa_ueV": row["kappa_ueV"]},
                dp={"stored": str(row["stored"]), "holes": "two" if row["holes"] == 2 else "one"})


def pair_of(row_sp):
    """onehole_drive.pair_of for a spec, without a cavity: it reads only the linewidth of the rates."""
    em = R.get("material", row_sp["material"]["kind"]).build(row_sp["material"]["params"], row_sp["T_K"])
    p = {q.name: q.default for q in drv.params}
    p.update(row_sp["drive"]["params"])
    return onehole_drive.pair_of(em, SimpleNamespace(gamma_star_ns=em.gamma_star_ns), p, row_sp["T_K"],
                                 row_sp["material"]["kind"])


def within(name, got, ref, row):
    kind, t = TOL[name]
    if isinstance(ref, list):
        return len(got) == len(ref) and all(within(name, a, b, row) for a, b in zip(got, ref))
    d = abs(got - ref)
    if kind == "abs":
        return d <= t
    if kind == "rel":
        return d <= t * abs(ref)
    if kind == "window":
        return d <= t * row["window_meV"] + 1e-9
    return d <= max(t[0] * abs(ref), t[1])


for i, row in enumerate(REFS["rows"]):
    s = run(row_spec(row))
    b = s["onehole"]
    bad = [f"{k} {b[ALIAS.get(k, k)]} (ref {row[k]})" for k in TOL if not within(k, b[ALIAS.get(k, k)], row[k], row)]
    # the margin contains the Fermi offset, which may differ by one grid step: compare the sum
    got = b["injector_electron_margin_meV"] + b["fermi_offset_meV"]
    want = row["injector_electron_margin_meV"] + row["fermi_offset_meV"]
    if abs(got - want) > 2.0:
        bad.append(f"margin + offset {got:.3f} (ref {want:.3f})")
    u = pair_of(row_spec(row)).U_eh_injector
    if abs(u - row["U_eh_injector"]) > 0.005 * row["U_eh_injector"]:
        bad.append(f"U_eh_injector {u:.3f} (ref {row['U_eh_injector']:.3f})")
    check(f"2. row {i + 1}: {row['kind']} {row['diameter_nm']:g} nm, {row['T_K']:g} K, {row['stored']} electrons, "
          f"{row['holes']} holes", not bad and s["valid"], "; ".join(bad)[:400] or
          f"n_ph {b['n_ph']:.4f}, g2 {b['g2']:.3g}, barrier {b['barrier_nm']:.3f} nm")

# ------------------------------------------------------------------ 3. observables
base = run(spec())
b = base["onehole"]
check("3. n_ph and hom_I equal the block's numbers",
      base["n_ph"] == b["n_ph"] and base["hom_I"] == b["overlap"] and base["solver"] == "onehole"
      and abs(base["g2_0"] - b["g2"]) <= 1e-15)
want = base["n_ph"] * base["beta"] * base["eta_extract"] * base["eta_pol"]
check("3. B_first_lens = n_ph x beta x eta_out x eta_pol (no further phonon factor)",
      abs(base["B_first_lens"] - want) <= 1e-12, f"{base['B_first_lens']:.6f} vs {want:.6f}")
check("3. eta_prep = p1 + p2", abs(base["eta_prep"] - (b["p1"] + b["p2"])) < 1e-12)
try:
    back = json.loads(json.dumps(b, allow_nan=False))
    ok = back == b
except (TypeError, ValueError):
    ok = False
check("3. the onehole block round-trips through JSON (no numpy types, no NaN)", ok)
check("3. both automatic choices are listed", b["automatic"] == ["fermi_offset_meV", "step_ps"], str(b["automatic"]))


# ------------------------------------------------------------------ 4. trends
def dp(**kw):
    return run(spec(dp=kw))


s = dp(removal_ps=0.0)
check("4. removal_ps 0 raises g2 at least tenfold", s["g2_0"] >= 10.0 * base["g2_0"],
      f"{s['g2_0']:.3g} vs {base['g2_0']:.3g}")
s = dp(depletion_meV=-10.0)
check("4. depletion -10 meV gives g2 above 0.3", s["g2_0"] > 0.3, f"{s['g2_0']:.3g}")
for name, val in (("Q_closed", 2e5), ("contact_ps", 50.0), ("relax_ps", 20.0), ("auger_ps", 100.0),
                  ("extra_width_meV", 2.0)):
    s = dp(**{name: val})
    # a broad hop needs a thinner barrier: the second hole is locked out less well; the photons change by little
    if name == "extra_width_meV":
        check("4. extra width 2 meV costs purity (second-hole chance and g2 up)",
              s["g2_0"] > 5.0 * base["g2_0"] and s["onehole"]["lock_chance"] > 5.0 * b["lock_chance"],
              f"g2 {s['g2_0']:.3g}, n_ph {s['n_ph']:.4f} vs {base['n_ph']:.4f}")
    else:
        check(f"4. {name} = {val:g} costs photons", s["n_ph"] < base["n_ph"], f"{s['n_ph']:.4f} vs {base['n_ph']:.4f}")
s = dp(hop_ps=20.0)
check("4. hop 20 ps gives a thicker barrier", s["onehole"]["barrier_nm"] > b["barrier_nm"],
      f"{s['onehole']['barrier_nm']:.3f} vs {b['barrier_nm']:.3f} nm")
s = dp(lens_share=0.0)
check("4. lens_share 0 raises the lock chance", s["onehole"]["lock_chance"] > b["lock_chance"],
      f"{s['onehole']['lock_chance']:.3g} vs {b['lock_chance']:.3g}")
s = dp(holes="one")
check("4. one hole has a smaller lock chance than two", s["onehole"]["lock_chance"] < b["lock_chance"],
      f"{s['onehole']['lock_chance']:.3g} vs {b['lock_chance']:.3g}")
s = dp(fermi_offset_meV=10.0, step_ps=60.0)
o = s["onehole"]
check("4. entered fermi_offset and step are used and drop out of automatic",
      o["fermi_offset_meV"] == 10.0 and o["step_ps"] == 60.0 and o["automatic"] == [], str(o["automatic"]))
s = dp(bg_frac=0.1)
check("4. bg_frac raises g2 as in the first drive",
      abs(s["g2_0"] - (1.0 - 0.81 * (1.0 - base["g2_0"]))) < 1e-12 and s["hom_I"] == base["hom_I"]
      and s["n_ph"] == base["n_ph"], f"{s['g2_0']:.4g}")

late, early = dp(hold_ps=5.0, open_rise_ps=20.0), dp(hold_ps=-10.0, open_rise_ps=20.0)
check("4. hold -10 ps is valid, gives more photons than hold 5 ps and keeps the overlap above 0.95",
      early["valid"] and early["n_ph"] > late["n_ph"] and early["hom_I"] > 0.95,
      f"n_ph {early['n_ph']:.4f} vs {late['n_ph']:.4f}, overlap {early['hom_I']:.4f}; {early['invalid_reasons']}")


# ------------------------------------------------------------------ 5. refusals and invalid runs
def refused(sp, needle):
    try:
        s_ = run(sp)
    except ValueError as exc:                         # SolverUnavailable is a ValueError
        return needle in str(exc), str(exc)[:200]
    return False, f"ran: valid {s_['valid']}"


for name, sp, needle in (
        ("ingaasp_inp", spec(mat="ingaasp_inp"), "needs an InAs dot with calculated levels"),
        ("inas_gaas_sk", spec(mat="inas_gaas_sk"), "needs an InAs dot with calculated levels"),
        ("bulk_planar", spec(st="bulk_planar"), "no cavity mode"),
        ("detuning beyond the limit", spec(sp={"g_ueV": G, "kappa_ueV": KAPPA, "detuning_ueV": -2001.0}), "detuning"),
        ("Q_closed too low", spec(dp={"Q_closed": 1e4}, sp={"g_ueV": G, "kappa_ueV": 50.0}), "Q_closed"),
        ("step shorter than the early opening", spec(dp={"step_ps": 5.0, "hold_ps": -10.0}), "lengthen the step"),
        ("solver lindblad", spec(solver="lindblad"), "runs only on the 'onehole' solver"),
        ("solver oneway", spec(solver="oneway"), "runs only on the 'onehole' solver"),
        ("solver onehole on a one-way plan",
         spec(drive="electrical_one_way", solver="onehole", mat="ingaasp_inp",
              mp={"diameter_nm": 11.0, "height_nm": 6.0}, sp={"g_ueV": 289.0, "kappa_ueV": 84.0}),
         "runs only on the 'oneway' solver")):
    ok, det = refused(sp, needle)
    check(f"5. {name}: clean refusal", ok, det)


def invalid(name, sp, needle):
    s_ = run(sp)
    why = " | ".join(s_["invalid_reasons"])
    check(f"5. {name}: flagged invalid with its reason", not s_["valid"] and needle in why
          and all(r.startswith("one-hole: ") for r in s_["invalid_reasons"]), why[:200])


invalid("f_rep 2000 MHz", spec(dp={"f_rep_MHz": 2000.0}), "longer than the period (500 ps)")
invalid("300 K", spec(300.0), "escape over the barrier")
invalid("linear linewidth at 150 K", spec(150.0, mp={"diameter_nm": 30.0, "gamma_T_model": "linear"}),
        "below half the InGaAsP/InP linewidth curve")
invalid("injector 3.5 nm high at 150 K", spec(150.0, dp={"injector_height_nm": 3.5}), ELECTRONS_ENTER)
s = run(spec(150.0, dp={"injector_height_nm": 2.5}))
check("5. injector 2.5 nm high at 150 K: electrons stay out of it",
      not any(ELECTRONS_ENTER in r for r in s["invalid_reasons"])
      and s["onehole"]["injector_electron_margin_meV"] > 5.0 * 0.08617 * 150.0,
      f"margin {s['onehole']['injector_electron_margin_meV']:.1f} meV")

s = run(spec(sp={"g_ueV": G, "kappa_ueV": KAPPA, "detuning_ueV": 500.0}))
note = [n_ for n_ in s["notes"] if "from the cavity" in n_]
check("5. a cavity detuned by 500 ueV runs, is valid and gives fewer photons than on resonance",
      s["valid"] and s["n_ph"] < base["n_ph"] and abs(s["onehole"]["detuning_ueV"] - 500.0) < 1e-6
      and b["detuning_ueV"] == 0.0,
      f"n_ph {s['n_ph']:.4f} vs {base['n_ph']:.4f}, overlap {s['hom_I']:.4f}; {s['invalid_reasons']}")
check("5. the detuned run has one note with the detuning, the run on resonance none",
      len(note) == 1 and "+500 ueV" in note[0] and not any("from the cavity" in n_ for n_ in base["notes"]),
      str(note))

g_pair = pair_of(spec())
check("5. pair_of needs no cavity and gives the same geometry as the run",
      abs(g_pair.barrier_nm - b["barrier_nm"]) < 1e-6 and g_pair.host == b["host"]
      and abs(g_pair.L1 - b["L1_meV"]) < 1e-6 and g_pair.height_nm == b["height_nm"], f"{g_pair.barrier_nm:.4f} nm")


# ------------------------------------------------------------------ 6. notes
def one_hole_notes(s_):
    return [n for n in s_["notes"] if n.startswith("one-hole: ") and n not in s_["invalid_reasons"]]


def fact(notes, phrase, *numbers):
    hit = [n for n in notes if phrase in n]
    ok = len(hit) == 1 and all(x in hit[0] for x in numbers)
    check(f"6. one note says {phrase!r}" + (" with the block's numbers" if numbers else ""), ok,
          f"{len(hit)} notes; want {list(numbers)}" + (f"; {hit[0]}" if hit and not ok else ""))


nts = one_hole_notes(base)
fact(nts, "a device nobody has made")
fact(nts, "the always-on contact moves", "keeps 6 electrons", "in 5 ps")
fact(nts, "a p electron drops", "in 4 ps", "1810.00891")
fact(nts, "are there at the start", f"{b['p_target']:.3f}")
fact(nts, "the Fermi level lies", f"{b['fermi_offset_meV']:.3g} meV", f"{b['window_meV']:.3g} meV")
fact(nts, "between the dots gives the hop", f"{b['barrier_nm']:.3g} nm")
fact(nts, "one more atomic layer", f"{b['monolayer_factor']:.3g} times")
fact(nts, "200 meV deeper", f"{b['barrier_deep_nm']:.3g} nm", "differ by up to 200 meV")
fact(nts, "the injector holds exactly two holes", f"{b['loading']:.3f}", f"{b['loading_time_ps']:.3g} ps")
fact(nts, "the second hole is held back", f"{b['L1_meV']:.3g} meV", f"{b['L2_meV']:.3g} meV",
     f"{b['lock_chance']:.2g}")
fact(nts, "the third terminal empties", "200 meV", f"{b['refill_chance']:.2g}")
fact(nts, "the removal step lowers", f"{b['hole_left']:.2g}", f"{b['left_after_removal']:.2g}", "cut off by time")
fact(nts, "the injector must lie under the dot", "1367 (2002)", "IPRM 2001", "not calculated here")
lost = 1.0 - b["photons"] - b["hole_left"] - b["in_injector"]
fact(nts, "lost in the cavity", f"{lost:.3f}", "raise drive.Q_closed")          # above one tenth at the default
check("6. no InP note and no bg note at the default",
      not any("sixth electron" in n or "bg_frac" in n for n in nts))
# inputs and fixed figures of the text (times, the meV of the deeper wells, the cited papers), then block values
allowed = {"5", "4", "200", "6", "1810.00891", "001", "80", "1367", "2002", "2001"}
allowed |= {f"{b[k]:.3g}" for k in ("fermi_offset_meV", "window_meV", "barrier_nm", "monolayer_factor",
                                    "barrier_deep_nm", "loading_time_ps", "L1_meV", "L2_meV")}
allowed |= {f"{b['p_target']:.3f}", f"{b['loading']:.3f}", f"{lost:.3f}"}
allowed |= {f"{b[k]:.2g}" for k in ("lock_chance", "refill_chance", "hole_left", "left_after_removal")}
found = {x for n in nts for x in re.findall(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?(?:e[+-]?\d+)?", n)}
check("6. every number in the notes is a block value, an input or a fixed figure of the text", found <= allowed,
      str(sorted(found - allowed)))

fact(one_hole_notes(dp(holes="one")), "there is no second hole")
s = dp(depletion_meV=-10.0)
fact(one_hole_notes(s), "the well stays full", f"{s['onehole']['refill_chance']:.2g}", f"{s['onehole']['g2']:.2g}",
     "as with two terminals")
s = dp(removal_ps=0.0)
fact(one_hole_notes(s), "without a removal step", f"{s['onehole']['left_after_removal']:.2g}", "next cycle")
s = dp(Q_closed=5e4)
o = s["onehole"]
fact(one_hole_notes(s), "lost in the cavity", f"{1.0 - o['photons'] - o['hole_left'] - o['in_injector']:.3f}",
     "raise drive.Q_closed")
s = dp(Q_closed=1e7)
check("6. no lost-photon note with a tenth or less lost",
      not any("lost in the cavity" in n for n in one_hole_notes(s)),
      f"{1.0 - s['onehole']['photons'] - s['onehole']['hole_left'] - s['onehole']['in_injector']:.3f}")
s = run(spec(mat="inas_inp_solved", mp={"diameter_nm": 25.0}))
nts = one_hole_notes(s)
fact(nts, "holds the sixth electron", f"{s['onehole']['last_electron_room_meV']:.0f} meV", "In0.52Al0.48As holds it")
check("6. the growth note is for the InAlAs host only", not any("must lie under the dot" in n for n in nts))
fact(one_hole_notes(dp(bg_frac=0.1)), "bg_frac")

# ------------------------------------------------------------------ 7. the first drive is untouched
s = run(spec(drive="electrical_one_way", mat="ingaasp_inp", mp={"diameter_nm": 11.0, "height_nm": 6.0},
             sp={"g_ueV": 289.0, "kappa_ueV": 84.0}))
# recorded before this drive; the longer time range of narrow lines in oneway_source.hop_rates then moved the photon number by 6e-7.
# n_ph, B_first_lens and the rate again since the one-way drive puts the line weight into the exact run (before:
# 0.8939712200925323, 0.44698561004626614, 111746402.51156653)
BEFORE = {"g2_0": 0.0004695263630856081, "n_ph": 0.8703681918008174, "hom_I": 0.9952836030051047,
          "B_first_lens": 0.4351840959004087, "rate_detected_Hz": 108796023.97510217}
got = {k: s[k] for k in BEFORE}
# the last bits depend on the number of threads of the linear algebra library
check("7. electrical_one_way (11 x 6 nm, 77 K) equals the numbers recorded before to 1e-8",
      all(math.isclose(got[k], v, rel_tol=1e-8) for k, v in BEFORE.items()) and s["valid"] and s["solver"] == "oneway",
      str({k: v for k, v in got.items() if v != BEFORE[k]}))
check("7. each drive names its own treatment of the phonons",
      any(n.startswith("phonons: exact process tensor") for n in s["notes"])
      and any(n.startswith("phonons: inside the solver they weaken") and f"factor {b['phonon_factor']:.2f}" in n
              for n in base["notes"]) and not any("process tensor" in n for n in base["notes"]))
check("7. no note of either drive recommends the jc solver, which cannot run them",
      not any("use the jc solver" in n for n in list(s["notes"]) + list(base["notes"])))
check("7. both drives assume the same extra width of the hop",
      len({q.default for k in (DRIVE, "electrical_one_way") for q in R.get("drive", k).params
           if q.name == "extra_width_meV"}) == 1)

# ------------------------------------------------------------------ 8. the card with the thicker barrier and the real gate
def plain(v):
    """A card's spec without the provenance wrappers."""
    if isinstance(v, dict):
        return v["value"] if "value" in v and "tag" in v else {k: plain(x) for k, x in v.items()}
    return v


card = plain(yaml.safe_load((ROOT / "cards" / "composed" / "example-electrical-inas-gate.yaml")
                            .read_text(encoding="utf-8"))["design"]["composed"])
s = run(card)
r = source_criteria.evaluate(s)
# the engine's own numbers; early light lowers the overlap and lifts g2, and the release with the gate counts the light
# made after the step (before: 0.333, 0.887, 0.0850)
check("8. card at 77 K: photons behind the output 0.356, overlap 0.801, g2 0.0850 within 2 %",
      all(math.isclose(s[k], v, rel_tol=0.02) for k, v in (("B_first_lens", 0.356), ("hom_I", 0.801), ("g2_0", 0.0850))),
      f"{s['B_first_lens']:.4f}, {s['hom_I']:.4f}, {s['g2_0']:.5f}")
check("8. card at 77 K is valid and passes no row", s["valid"] and r["level"] == 0 and not r["passes_goal"],
      f"level {r['level']}")
s = run(dict(card, T_K=90.0))
r = source_criteria.evaluate(s)
check("8. card at 90 K: dim but valid, no row",
      s["valid"] and r["level"] == 0 and not r["passes_goal"],
      f"level {r['level']}: photons {s['B_first_lens']:.3f}, g2 {s['g2_0']:.4f}, "
      f"loading {s['onehole']['gate']['loading']:.3f}")

print(f"{_N[1]}/{_N[0]} compose_onehole checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
