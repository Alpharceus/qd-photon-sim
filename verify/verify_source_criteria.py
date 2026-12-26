"""Checks of the boson-sampler source criteria (fsim_core/compose/source_criteria.py).

The limits below are typed in from the separate sampler calculation, not read from the module. Exit 0 iff every check passes.

Run:  python verify/verify_source_criteria.py
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core.compose import engine, ensure_loaded            # noqa: E402
from fsim_core.compose import source_criteria as sc            # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def example(name):
    return yaml.safe_load((ROOT / "cards" / "composed" / f"{name}.yaml").read_text(encoding="utf-8"))["design"]["composed"]


TABLE = {2: (0.05, 0.90, 0.05), 3: (0.15, 0.94, 0.03), 4: (0.30, 0.96, 0.02), 5: (0.50, 0.96, 0.01)}
NAMES = ("photons", "overlap", "g2")

check("levels and limits are those of the hand calculation", {l.n: (l.photons, l.overlap, l.g2) for l in sc.LEVELS} == TABLE)

for n, lim in TABLE.items():
    r = sc.check(*lim)
    row = next(x for x in r["rows"] if x["n"] == n)
    check(f"{n} photons: limits met exactly pass", row["ok"] and r["level"] >= n, f"level {r['level']}")
    for i, q in enumerate(NAMES):
        v = list(lim)
        v[i] += 1e-9 if q == "g2" else -1e-9
        r = sc.check(*v)
        row = next(x for x in r["rows"] if x["n"] == n)
        check(f"{n} photons: {q} just outside its limit fails and is named",
              not row["ok"] and not row[q]["ok"] and r["level"] < n and q in r["missing"],
              f"level {r['level']}, missing {r['missing']}")

check("limits tighten with n", all(b.photons >= a.photons and b.overlap >= a.overlap and b.g2 <= a.g2
                                   for a, b in zip(sc.LEVELS, sc.LEVELS[1:])))
mono = True
for p in (0.0, 0.05, 0.1, 0.15, 0.3, 0.4, 0.5, 1.0):
    for m in (0.5, 0.9, 0.93, 0.94, 0.96, 1.0):
        for g in (0.0, 0.01, 0.02, 0.03, 0.05, 0.1):
            r = sc.check(p, m, g)
            mono &= all(x["ok"] == (x["n"] <= r["level"]) for x in r["rows"])
check("levels are monotone: every level up to the reported one passes, none above it", mono)

r = sc.check(0.9, 0.99, 0.001)
check("goal is 4; the top level leaves nothing missing", r["goal"] == 4 and r["passes_goal"] and r["level"] == 5 and r["missing"] == [])
r = sc.check(0.2, 0.95, 0.025)
check("3 photons: goal not passed, the three numbers short of 4 are named",
      r["level"] == 3 and not r["passes_goal"] and r["missing"] == list(NAMES))

for bad, label in ((math.nan, "NaN"), (None, "None"), (math.inf, "infinity")):
    for i, q in enumerate(NAMES):
        v = [0.9, 0.99, 0.001]
        v[i] = bad
        r = sc.check(*v)
        check(f"{label} {q} fails its limit and is named", r["level"] == 0 and r["missing"] == [q]
              and all(x[q]["value"] is None and not x[q]["ok"] for x in r["rows"]))

check("no photons per cycle gives None", sc.evaluate({"B_first_lens": math.nan, "hom_I": 0.99, "g2_0": 0.0}) is None)
check("no overlap gives None", sc.evaluate({"B_first_lens": 0.5, "hom_I": None, "g2_0": 0.0}) is None)

for name in ("example-electrical-inas", "example-electrical-ingaasp", "example-electrical-q200k-inas",
             "example-electrical-inas-gate", "example-electrical-inas-narrow"):
    s = engine.evaluate_spec(example(name))["scalars"]
    r = sc.evaluate(s)
    check(f"{name}: B_first_lens equals n_ph x eta_out", abs(s["B_first_lens"] - s["n_ph"] * s["eta_out"]) < 1e-12,
          f"{s['B_first_lens']:.6f} = {s['n_ph']:.6f} x {s['eta_out']:.4f}")
    check(f"{name}: evaluated through the engine", r is not None and r["rows"][0]["photons"]["value"] == s["B_first_lens"],
          "no result" if r is None else f"level {r['level']}: photons {s['B_first_lens']:.3f}, overlap {s['hom_I']:.4f}, "
          f"g2 {s['g2_0']:.5f}")
    if name in ("example-electrical-q200k-inas", "example-electrical-inas-narrow"):
        check(f"{name}: passes the goal of 4 photons", r is not None and r["passes_goal"])
    if name == "example-electrical-inas-gate":          # the light that leaves early through the closed output
        check(f"{name}: passes no row", r is not None and r["level"] == 0)

cw = example("example-pillar-resonant")
cw["drive"] = {"kind": "cw_resonant", "params": {}}
check("a cw design gives None", sc.evaluate(engine.evaluate_spec(cw)["scalars"]) is None)

print(f"{_N[1]}/{_N[0]} source criteria checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
