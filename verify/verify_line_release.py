"""Checks of the release of the stored photon with a real gate (fsim_core/line_release.py) and of the InGaAsP source
that uses it (compose drive electrical_one_way).

The reference numbers below are typed in from separate calculations (their own many-hole diagonalisation, their own
five-state equation and their own models of the cycle), not read from the module. All are calculated; nothing was
measured. Exit 0 iff every check passes.

Run:  python verify/verify_line_release.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import line_release as lr                        # noqa: E402
from fsim_core.compose import engine, ensure_loaded             # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def example(name, T=77.0, **parts):
    k = yaml.safe_load((ROOT / "cards" / "composed" / f"{name}.yaml").read_text(encoding="utf-8"))["design"]["composed"]
    s = {"schema": k["schema"], "solver": "auto", "T_K": T}
    for part in ("material", "structure", "drive", "setup"):
        own = {a: x["value"] for a, x in (k[part].get("params") or {}).items()}
        s[part] = {"kind": k[part]["kind"], "params": {**own, **parts.get(part, {})}}
    return s


_SEEN = {}
_GATE_LINE = lr.gate_line


def _record(states, pair, tau_ps, lever, T_K, distance_nm, *a):
    _SEEN.update(states=states, pair=pair, tau=tau_ps, lever=lever, distance=distance_nm)
    return _GATE_LINE(states, pair, tau_ps, lever, T_K, distance_nm, *a)


lr.gate_line = _record


def scalars(name, T=77.0, **parts):
    return engine.evaluate_spec(example(name, T, **parts))["scalars"]


CARD = "example-electrical-q200k-ingaasp"
card = scalars(CARD)

# ------------------------------------------------------------------ 1. lines of B, 11 nm dot
# independent many-hole diagonalisation: (meV against the six-hole line, weight) of the strongest lines
TABLE = {4: ((8.0, 0.66), (-9.4, 0.33)), 5: ((4.0, 0.45), (-6.5, 0.37), (-19.3, 0.12)), 6: ((0.0, 0.80), (-19.9, 0.20)),
         7: ((-1.6, 0.42), (-2.9, 0.37)), 8: ((-4.0, 0.66), (-5.0, 0.24))}
table = lr.lines(_SEEN["states"])
for N, want in TABLE.items():
    got = table[N][:len(want)]
    ok = len(got) == len(want) and all(abs(d - e) <= 0.1 and abs(w - v) <= 0.01 for (d, w), (e, v) in zip(got, want))
    check(f"1. lines with {N} holes", ok, ", ".join(f"{d:+.2f} ({w:.3f})" for d, w in got))

# ------------------------------------------------------------------ 2. five holes with the electron in B, level -105 meV
for T, want in ((77.0, 0.62), (100.0, 0.66), (120.0, 0.67)):
    scalars(CARD, T)
    p = lr.holes_with_electron(_SEEN["pair"], _SEEN["tau"], _SEEN["lever"], -105.0, T)
    check(f"2. five holes at {T:g} K: {want} within 0.01", abs(p[5] - want) <= 0.01, f"{p[5]:.3f}")

# ------------------------------------------------------------------ 3. field shift
d = 14.0
check("3. dipole 0.4 nm over 14 nm at -105 meV: 3 meV down, or up with the other sign",
      abs(lr.field_shift_meV(-105.0, d) + 3.0) <= 1e-9 and abs(lr.field_shift_meV(-105.0, d, sign=1.0) - 3.0) <= 1e-9)
quad = lr.field_shift_meV(-105.0, d, 0.14, -1.0, 0.19)
check("3. 0.14 nm with 0.19 ueV/(kV/cm)^2, both downward, -105 meV: 2.6 meV within 0.1", abs(quad + 2.6) <= 0.1,
      f"{quad:.2f}")

# ------------------------------------------------------------------ 4. the old card setting (hold 50 ps)
old = scalars(CARD, drive={"hold_ps": 50.0})["oneway"]
check("4. stored photon at the opening 0.556 within 0.012", abs(old["stored_at_open"] - 0.556) <= 0.012,
      f"{old['stored_at_open']:.4f}")
lr.EXACT_SHIFT_MEV, shift = 3.0, lr.EXACT_SHIFT_MEV
three = scalars(CARD, drive={"hold_ps": 50.0})["oneway"]["release"]
lr.EXACT_SHIFT_MEV = shift
check("4. exact run at a 3 meV shift: overlap 0.976 within 0.01", abs(three["overlap_exact"] - 0.976) <= 0.01,
      f"{three['overlap_exact']:.4f}")

# ------------------------------------------------------------------ 5. the example and the wide line
check("5. InGaAsP example: 0.445 photons behind the output within 3 %", abs(card["B_first_lens"] / 0.445 - 1.0) <= 0.03,
      f"{card['B_first_lens']:.4f}")
# overlaps and g2 of this section: the engine's own, with the light that leaves early through the closed output
check("5. InGaAsP example: overlap 0.966 within 0.005", abs(card["hom_I"] - 0.966) <= 0.005, f"{card['hom_I']:.4f}")
wide = scalars(CARD, material={"gamma_T_model": "inp_wide"})
check("5. InGaAsP example with inp_wide: overlap 0.88 within 0.01", abs(wide["hom_I"] - 0.88) <= 0.01,
      f"{wide['hom_I']:.4f}")
inas = scalars("example-electrical-inas-gate", material={"gamma_T_model": "inp_wide"},
               drive={"fill_ps": 1000.0, "wait_ps": 450.0})
for label, got, want, tol in (("photons", inas["B_first_lens"], 0.328, 0.03 * 0.328), ("overlap", inas["hom_I"], 0.879, 0.005),
                              ("g2", inas["g2_0"], 0.123, 0.03 * 0.123)):
    check(f"5. InAs gate example, inp_wide, fill 1000, wait 450: {label} {want}", abs(got - want) <= tol, f"{got:.4f}")

# ------------------------------------------------------------------ 6. the wide line and the note
NOTE = "has not been measured for this kind of dot"
for T, want in ((77.0, 0.5), (100.0, 1.2), (120.0, 2.2)):
    s = scalars(CARD, T, material={"gamma_T_model": "inp_wide"})
    got = s["gamma_star_ns"] * 6.582119569e-4
    check(f"6. inp_wide at {T:g} K: {want} meV", abs(got - want) <= 1e-9, f"{got:.6f}")
for name in (CARD, "example-electrical-inas-gate"):
    for model, has in (("lo_phonon", True), ("inp_wide", False)):
        out = engine.evaluate_spec(example(name, material={"gamma_T_model": model}))
        check(f"6. {name}, {model}: the width note is {'there' if has else 'absent'} and the run valid",
              (NOTE in repr(out)) == has and bool(out["scalars"]["valid"]))

print(f"{_N[1]}/{_N[0]} checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
