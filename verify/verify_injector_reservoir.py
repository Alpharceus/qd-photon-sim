"""Checks of fsim_core/injector_reservoir.py (refill of the one-way source's injector dot from its electron well).

The reference numbers in verify/data/injector_reservoir_refs.json come from a separate calculation (a plane-wave sum
with Hermite products) that uses no code of fsim_core. Exit 0 iff every check passes.

Run:  python verify/verify_injector_reservoir.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402

from fsim_core import injector_reservoir as ir                 # noqa: E402

_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


REFS = json.loads((ROOT / "verify" / "data" / "injector_reservoir_refs.json").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ 1. form factors
worst = max(abs(ir.shell_form(r["N"], r["x"]) - r["value"]) for r in REFS["form"])
check(f"1. shell_form against {len(REFS['form'])} reference values (1e-9)", worst <= 1e-9, f"worst {worst:.2e}")
x = np.linspace(0.0, 80.0, 160001)
h = x[1] - x[0]
simpson = lambda f: float(h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum()))
areas = [simpson(ir.shell_form(N, x)) for N in range(5)]
check("1. integral of shell_form over x = 1 for N = 0..4 (1e-6)", max(abs(a - 1.0) for a in areas) <= 1e-6,
      ", ".join(f"{a:.8f}" for a in areas))
t = 0.2
for xm in (0.0, 0.5, 2.0):
    got = sum(t**N * (N + 1) * ir.shell_form(N, xm) for N in range(15))
    want = math.exp(-xm * (1.0 - t) / (1.0 + t)) / (1.0 - t**2)
    check(f"1. Mehler's formula at t = {t}, x = {xm:g} (1e-7)", abs(got - want) <= 1e-7, f"{got:.9f} vs {want:.9f}")

# ------------------------------------------------------------------ 2. Fermi level
worst = max(abs(ir.fermi_level_meV(r["density_cm2"], REFS["mass"], r["T_K"]) - r["value"]) for r in REFS["fermi"])
check(f"2. fermi_level_meV against {len(REFS['fermi'])} reference values (0.01 meV)", worst <= 0.01, f"worst {worst:.2e}")
got = ir.fermi_level_meV(1.2e12, 0.05, 1.0)
want = 2.0 * math.pi * 38.09982 * 1.2e12 * 1e-14 / 0.05
check("2. T = 1 K gives 2 pi 38.09982 n / m", abs(got - want) <= 1e-6, f"{got:.6f} vs {want:.6f}")
n, T = 1e6, 300.0
kT = ir.KB_MEV_K * T
got = ir.fermi_level_meV(n, 0.05, T)
want = kT * math.log(2.0 * math.pi * 38.09982 * n * 1e-14 / (0.05 * kT))
check("2. very low density gives the Boltzmann value", abs(got - want) <= 1e-4, f"{got:.4f} vs {want:.4f}")

# ------------------------------------------------------------------ 3. refill chance
bad_c, bad_r, worst_c, worst_r, n_rates = [], [], 0.0, 0.0, 0
for r in REFS["chance"]:
    res = ir.Reservoir(r["fermi_meV"], fill_ps=REFS["fill_ps"], fill_level_meV=3.0 + r["U_meV"])
    rates = ir.refill_rates(res, ir.places(r["E1_meV"], r["U_meV"], r["gap_meV"], 1), r["gap_meV"], r["T_K"])
    c = ir.refill_chance(rates, REFS["step_ps"])
    diff = abs(c - r["chance"])
    if not (diff <= 0.03 * r["chance"] or diff <= 1e-8):
        bad_c.append((r["dot"], r["T_K"], r["fermi_meV"], c, r["chance"]))
    if r["chance"] > 1e-6:
        worst_c = max(worst_c, diff / r["chance"])
    for got, want in zip(rates, r["rates_per_ps"]):
        if want > 1e-9:
            n_rates += 1
            worst_r = max(worst_r, abs(got / want - 1.0))
            if abs(got / want - 1.0) > 0.03:
                bad_r.append((r["dot"], r["T_K"], r["fermi_meV"], got, want))
check(f"3. refill chance of {len(REFS['chance'])} reference cases within 3 % or 1e-8", not bad_c,
      f"worst relative (chance > 1e-6) {worst_c:.2e}; {bad_c[:2]}")
check(f"3. every reference rate above 1e-9 / ps ({n_rates}) within 3 %", not bad_r, f"worst {worst_r:.2e}; {bad_r[:2]}")

# ------------------------------------------------------------------ 4. narrow level without phonons
res = ir.Reservoir(50.0, fill_level_meV=26.0, width_meV=0.05, huang_rhys=0.0)
gap, T = 125.0, 77.0
group = ((30.0, 4, 1),)
got = ir.refill_rates(res, group, gap, T)[0]
occ = 1.0 / (math.exp((30.0 - 50.0) / (ir.KB_MEV_K * T)) + 1.0)
want = 4 * occ * ir.shell_form(1, 2.0 * 30.0 / gap) / ir.shell_form(0, 2.0 * 26.0 / gap) / res.fill_ps
check("4. narrow level inside the band: places x occupation x form / form_fill / fill_ps within 1 %",
      abs(got / want - 1.0) <= 0.01, f"{got:.6g} vs {want:.6g}")
got = ir.refill_rates(res, ((-20.0, 4, 1),), gap, T)[0]
check("4. a level 20 meV below the edge gets nothing", got == 0.0, f"{got:.3g}")


# ------------------------------------------------------------------ 5. trends and input checks
def chance(fermi, step=50.0):
    pl = ir.places(-114.2, 23.0, 160.0)
    return ir.refill_chance(ir.refill_rates(ir.Reservoir(fermi, fill_level_meV=26.0), pl, 160.0, 150.0), step)


by_depth = [chance(f) for f in (60.0, 0.0, -40.0, -80.0, -130.0, -200.0)]
check("5. the chance falls with the depletion", all(a > b for a, b in zip(by_depth, by_depth[1:])),
      ", ".join(f"{v:.3g}" for v in by_depth))
by_step = [chance(-40.0, s) for s in (0.0, 10.0, 50.0, 200.0)]
check("5. the chance rises with the step length", by_step[0] == 0.0 and all(a < b for a, b in zip(by_step, by_step[1:])),
      ", ".join(f"{v:.3g}" for v in by_step))
for name, call in (("fill_ps", lambda: ir.Reservoir(0.0, fill_ps=0.0)),
                   ("width_meV", lambda: ir.Reservoir(0.0, width_meV=-1.0)),
                   ("fermi_meV", lambda: ir.Reservoir(float("nan"))),
                   ("huang_rhys", lambda: ir.Reservoir(0.0, huang_rhys=-0.1)),
                   ("x", lambda: ir.shell_form(1, -1.0)),
                   ("N", lambda: ir.shell_form(-1, 1.0)),
                   ("density_cm2", lambda: ir.fermi_level_meV(0.0, 0.05, 77.0)),
                   ("T_K", lambda: ir.refill_rates(ir.Reservoir(0.0), ir.places(0.0, 20.0, 100.0), 100.0, 0.0)),
                   ("gap_meV", lambda: ir.places(0.0, 20.0, 0.0)),
                   ("electrons_left", lambda: ir.places(0.0, 20.0, 100.0, 2)),
                   ("step_ps", lambda: ir.refill_chance((1.0,), -1.0))):
    try:
        call()
        ok, det = False, "no error"
    except ValueError as exc:
        ok, det = str(exc).startswith(name + " "), str(exc)
    check(f"5. ValueError names {name}", ok, det)

print(f"\n{_N[1]}/{_N[0]} injector_reservoir checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
