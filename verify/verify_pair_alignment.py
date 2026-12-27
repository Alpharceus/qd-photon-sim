"""Checks of the calculated alignment of the two dots at the step (fsim_core/pair_alignment.py).

The numbers below are worked out by hand or by programs written apart from the module, not read from it. Exit 0 iff
every check passes.

Run:  python verify/verify_pair_alignment.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import pair_alignment as pa                      # noqa: E402
from fsim_core.compose import engine, ensure_loaded             # noqa: E402

ensure_loaded()
_N = [0, 0]
IGAP, INAS = "example-electrical-q200k-ingaasp", "example-electrical-inas-narrow"


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def scalars(card, **drive):
    """Scalars of a composed example card with drive parameters replaced."""
    k = yaml.safe_load((ROOT / "cards" / "composed" / f"{card}.yaml").read_text(encoding="utf-8"))["design"]["composed"]
    s = {"schema": k["schema"], "solver": "auto", "T_K": k["T_K"]["value"]}
    for part in ("material", "structure", "drive", "setup"):
        s[part] = {"kind": k[part]["kind"],
                   "params": {a: x["value"] for a, x in (k[part].get("params") or {}).items()}}
    s["drive"]["params"].update(drive)
    return engine.evaluate_spec(s)["scalars"]


def block(s):
    return s.get("oneway") or s.get("onehole")


def three(s):
    return s["n_ph"], s["hom_I"], s["g2_0"]


def shown(values):
    return ", ".join(f"{v:.5g}" for v in values)


# 1. by hand: 1.602e-19 C x 1e15 m^-2 / (8.854e-12 F/m x 12.5) = 1.448e6 V/m
got = pa.sheet_field_kVcm(1e11, 12.5)
check("1. a sheet of 1e11 per cm2 at eps_r 12.5 gives 14.48 kV/cm within 0.02", abs(got - 14.48) <= 0.02, f"{got:.4f}")

base = {card: scalars(card) for card in (IGAP, INAS)}
mis = {card: block(s)["pair_mismatch_meV"] for card, s in base.items()}

# 2. two separate programs give 77 and 115 meV, a third 61 to 112
check("2. InGaAsP card: the dots are 60 to 116 meV apart", 60.0 <= mis[IGAP] <= 116.0, f"{mis[IGAP]:.2f}")
# 3. by hand: 57.4 + 28.0 - 9.9 + 36.4 - 6.2 = 105.7
check("3. InAs card: the dots are 105.7 meV apart within 4", abs(mis[INAS] - 105.7) <= 4.0, f"{mis[INAS]:.2f}")

for card, start_field in ((IGAP, 18.0), (INAS, 7.1)):
    assumed, info = base[card], block(base[card])
    need_F, need_N, m0 = info["pair_needed_field_kVcm"], info["pair_needed_sheet_cm2"], mis[card]

    def field_for(x):
        """Counter field with a mismatch of x meV: the mismatch falls linearly from m0 at the default field to 0."""
        return need_F - x * (need_F - start_field) / m0

    # 4.
    by_field = scalars(card, counter_field_kVcm=need_F)
    by_sheet = scalars(card, barrier_sheet_cm2=need_N)
    got = block(by_field)["pair_mismatch_meV"], block(by_sheet)["pair_mismatch_meV"]
    check(f"4. {card}: the needed field and the needed sheet put back in leave no mismatch",
          max(abs(v) for v in got) < 1e-6, f"F {need_F:.3f} kV/cm, N {need_N:.3g} cm^-2: {got[0]:.2g}, {got[1]:.2g}")
    # 5.
    far = scalars(card, pair_levels="calculated")
    check(f"5. {card}: calculated balance at the default field: below 0.01 photons per cycle",
          0.0 <= far["n_ph"] < 0.01 and all(math.isfinite(v) for v in three(far)), shown(three(far)))
    # 6.
    lined = scalars(card, pair_levels="calculated", counter_field_kVcm=need_F)
    ref = scalars(card, counter_field_kVcm=need_F)
    check(f"6. {card}: calculated balance at the needed field gives the assumed run to 1e-6",
          all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(three(lined), three(ref)))
          and all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(three(lined), three(assumed))), shown(three(lined)))
    # 7.
    # the best level lies about 1 meV on the side the voltage edge comes from: InGaAsP, which steps down from the
    # fill without a wait, peaks near +1 meV
    far_x = 3.0 if card == IGAP else 1.0
    off = {x: scalars(card, pair_levels="calculated", counter_field_kVcm=field_for(x)) for x in (far_x, -far_x)}
    check(f"7. {card}: {far_x:g} meV off to either side lowers the photons",
          all(s["n_ph"] < lined["n_ph"] for s in off.values())
          and all(abs(block(s)["pair_mismatch_meV"] - x) < 1e-6 for x, s in off.items()),
          f"{off[-far_x]['n_ph']:.5f}, {lined['n_ph']:.5f}, {off[far_x]['n_ph']:.5f}")
    if card == INAS:
        s = scalars(card, pair_levels="calculated", counter_field_kVcm=field_for(30.0))
        check("7. InAs card 30 meV off: 0.015 to 0.06 photons per cycle", 0.015 <= s["n_ph"] <= 0.06, shown(three(s)))
    # 8.
    drive = {"pair_levels": "assumed", "counter_field_kVcm": start_field, "barrier_sheet_cm2": 0.0}
    if card == IGAP:
        drive["injector_depth_meV"] = 0.0
    a = json.dumps(assumed, sort_keys=True, default=repr)
    b = json.dumps(scalars(card, **drive), sort_keys=True, default=repr)
    check(f"8. {card}: the new parameters written out at their defaults change nothing", a == b)

# 9.
got = block(scalars(IGAP, injector_depth_meV=92.0))["pair_mismatch_meV"]
check("9. InGaAsP card: an injector 92 meV deeper lowers the mismatch by 92", abs(mis[IGAP] - got - 92.0) < 1e-9,
      f"{mis[IGAP]:.3f} - {got:.3f}")

print(f"{_N[1]}/{_N[0]} pair alignment checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
