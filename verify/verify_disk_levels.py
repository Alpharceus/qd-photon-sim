"""Checks of the calculated dot levels (fsim_core/disk_levels.py) and of the switch that uses them.

The expected numbers come from programs written before the module existed (a second one-band program and the four-band
programs of the design notes), from closed forms (finite well, finite disk) and from the published material tables.
The values of section 9 were computed with a copy of the simulator taken before the switch was added. Exit 0 iff every
check passes.

Run:  python verify/verify_disk_levels.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import disk_levels as dl                        # noqa: E402
from fsim_core import dot_levels                               # noqa: E402
from fsim_core import materials as M                           # noqa: E402
from fsim_core.compose import engine, ensure_loaded            # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def near(name, value, expected, tol, unit="meV", detail=""):
    check(f"{name}: {expected:g} +- {tol:g} {unit}", abs(value - expected) <= tol,
          f"{value:.2f}" + (f"; {detail}" if detail else ""))


# ------------------------------------------------------------------ 1. InAs flat disk in InAlAs, 77 K
for h, D, sp, sp_tol, pd, line, line_tol in ((4.40, 25.0, 30.0, 5.0, None, 1742.0, 30.0),
                                             (3.57, 16.0, 57.0, 10.0, 66.0, 1550.0, 25.0)):
    t = time.time()
    d = dl.disk_dot("InAlAs", "InAs", h, D, 77.0, 6)
    seconds = time.time() - t
    tag = f"1. InAs/InAlAs {h:g} x {D:g} nm"
    near(f"{tag}, electron s-p", d.D_e_meV, sp, sp_tol)
    if pd is not None:
        near(f"{tag}, electron p-d", d.D_e2_meV, pd, 12.0)
    near(f"{tag}, line with six electrons", d.line_nm, line, line_tol, "nm")
    check(f"{tag}: one dot takes at most 5 s", seconds <= 5.0, f"{seconds:.2f} s")

U_ee, U_eh, B_e, B_h = 20.0, 17.0, 500.0, 200.0
expected = {0: -U_eh, 2: U_ee - 2 * U_eh, 6: 3.5 * U_ee - 5 * U_eh}
got = {n: dl.photon_energy(1500.0, B_e, B_h, U_ee, U_eh, n) - (1500.0 - B_e - B_h) for n in expected}
check("1. photon energy: neutral - U_eh, two electrons U_ee - 2 U_eh, six 3.5 U_ee - 5 U_eh",
      all(math.isclose(got[n], expected[n], abs_tol=1e-9) for n in expected), str(got))

# ------------------------------------------------------------------ 2. InAs disk in InP, 16 nm wide
for h in (3.0, 4.0, 5.5):
    sp = {const: (dl.electron_level("InP", "InAs", h, 16.0, 77.0, 0, constant_mass=const)[0]
                  - dl.electron_level("InP", "InAs", h, 16.0, 77.0, 1, constant_mass=const)[0])
          for const in (False, True)}
    check(f"2. InAs/InP h = {h:g} nm: s-p between 50 and 75 meV", 50.0 <= sp[False] <= 75.0, f"{sp[False]:.1f}")
    check(f"2. InAs/InP h = {h:g} nm, constant mass: s-p between 88 and 105 meV", 88.0 <= sp[True] <= 105.0,
          f"{sp[True]:.1f}")

# ------------------------------------------------------------------ 3. four-band holes
d = dl.disk_dot("InAlAs", "InAs", 3.57, 16.0, 77.0, 6)
near("3. 3.57 x 16 nm with six electrons, first hole gap", d.D_h_meV, 38.0, 4.0)
check("3. F of the ground state is 3/2", d.hole_levels_meV[0] == (0.0, 1.5), str(d.hole_levels_meV[:3]))
inj = dl.disk_dot("InAlAs", ("InAsSb", 0.24, 0.67, 0.0), 1.4675, 10.0, 77.0, 0)
near("3. injector InAs0.76Sb0.24 1.4675 x 10 nm, first hole gap", inj.D_h_meV, 44.0, 4.0)
# from a separate script that builds the alloy itself from the published bowings
inj = dl.disk_dot("InAlAs", ("InGaAsSb", 0.4, 0.164), 8 * 0.2935, 9.0, 77.0, 0)
near("3. injector In0.6Ga0.4As0.84Sb0.16 2.348 x 9 nm, electron depth", inj.B_e_meV, 145.1, 0.5)
near("3. the same injector, first hole gap", inj.hole_levels_meV[1][0], 37.6, 0.3)
near("3. the same injector, second hole gap", inj.hole_levels_meV[2][0], 57.0, 0.3)

# ------------------------------------------------------------------ 4. strain off, bands apart, very wide disk
T, h, D = 77.0, 4.0, 400.0
dot, host = dl.dot_material("InAs", T), dl.host_material("InAlAs")
ec_dot, ec_host = M.band_edges(dot, T)[1], M.band_edges(host, T)[1]
well = dot_levels.finite_well_1d(1e3 * (ec_host - ec_dot), h, dot.p["m_e"], host.p["m_e"]).energies_meV[0]
# the electron's error falls linearly with the z cell (light mass, sharp step): a ten times finer grid here
depth = dl.electron_level("InAlAs", "InAs", h, D, T, 0, constant_mass=True, strain=False, refine=10)[0]
near("4. electron of a 400 nm wide disk is the finite well", 1e3 * (ec_host - ec_dot) - depth, well, 1.0)
V = 1e3 * (dot.p["vbo"] - host.p["vbo"])
well = dot_levels.finite_well_1d(V, h, M.hh_mass_z(dot), M.hh_mass_z(host)).energies_meV[0]
depth = dl.hole_states("InAlAs", "InAs", h, D, T, 1.5, 1, strain=False, coupled=False, refine=3)[0][0]
near("4. heavy hole of a 400 nm wide disk is the finite well", V - depth, well, 1.0)

# ------------------------------------------------------------------ 5. in-plane s-p gap of a disk
# InAs in InP, no strain, constant mass, 30 nm high (the motion along z is nearly separate), 16 nm wide, barrier of 10 nm
host = dl.host_material("InP")
V = 1e3 * (M.band_edges(host, T)[1] - M.band_edges(dot, T)[1])
E_z = dot_levels.finite_well_1d(V, 30.0, dot.p["m_e"], host.p["m_e"]).energies_meV[0]
disk = dot_levels.finite_disk_2d(V - E_z, 8.0, dot.p["m_e"], host.p["m_e"])
sp = [dl.electron_level("InP", "InAs", 30.0, 16.0, T, m, constant_mass=True, strain=False, pad=10.0, extra=16.0)[0]
      for m in (0, 1)]
near("5. s-p gap of a disk is the finite disk's", sp[0] - sp[1], disk.E1_meV - disk.E0_meV, 3.0)

# ------------------------------------------------------------------ 6. Kramers partners and the grid
pairs = [(dl.hole_states("InAlAs", "InAs", 3.57, 16.0, 77.0, F), dl.hole_states("InAlAs", "InAs", 3.57, 16.0, 77.0, -F))
         for F in (0.5, 1.5, 2.5)]
worst = max(abs(a[0] - b[0]) for plus, minus in pairs for a, b in zip(plus, minus))
check("6. +F and -F give the same hole energies within 1e-6 meV", worst < 1e-6, f"{worst:.1e}")
moved = [abs(dl.electron_level("InAlAs", "InAs", 3.57, 16.0, 77.0, m)[0]
             - dl.electron_level("InAlAs", "InAs", 3.57, 16.0, 77.0, m, refine=2)[0]) for m in (0, 1, 2)]
check("6. grid step halved: electron levels move less than 1 meV", max(moved) < 1.0, f"{max(moved):.3f}")
moved = [abs(a[0] - b[0]) for F in (0.5, 1.5, 2.5) for a, b in
         zip(dl.hole_states("InAlAs", "InAs", 3.57, 16.0, 77.0, F),
             dl.hole_states("InAlAs", "InAs", 3.57, 16.0, 77.0, F, refine=2))]
check("6. grid step halved: hole levels move less than 1 meV", max(moved) < 1.0, f"{max(moved):.3f}")

# ------------------------------------------------------------------ 7. materials
TABLE = {
    "InSb": dict(a300=6.4794, da_dT=3.48e-5, Eg_G=0.235, alpha_G=0.32e-3, beta_G=170.0, Eg_X=0.63, Eg_L=0.93,
                 d_so=0.81, m_e=0.0135, g1=34.8, g2=15.5, g3=16.5, vbo=0.0, a_c=-6.94, a_v=-0.36, b=-2.0, C11=684.7,
                 C12=373.5),
    "GaSb": dict(a300=6.0959, da_dT=4.72e-5, Eg_G=0.812, alpha_G=0.417e-3, beta_G=140.0, Eg_X=1.141,
                 alpha_X=0.475e-3, beta_X=94.0, Eg_L=0.875, alpha_L=0.597e-3, beta_L=140.0, d_so=0.76, m_e=0.039,
                 g1=13.4, g2=4.7, g3=6.0, vbo=-0.03, a_c=-7.5, a_v=-0.8, b=-2.0, C11=884.2, C12=402.6),
}
for name, values in TABLE.items():
    bad = {k: getattr(M.BINARIES[name], k) for k, v in values.items() if getattr(M.BINARIES[name], k) != v}
    check(f"7. {name} has the table values", not bad, str(bad))
hand = 0.089 * 0.235 + 0.911 * 0.417 - 0.089 * 0.911 * 0.938
gap = M.bandgap(M.InAsSb(0.089, 0.0), 0.0)
check("7. gap of InAs0.911Sb0.089 at 0 K is the formula by hand", math.isclose(gap, hand, abs_tol=1e-9),
      f"{gap:.6f} eV, by hand {hand:.6f} eV")
old = M.bandgap(M.InAsSb(0.089, 0.0, 0.67, 0.0), 0.0)
check("7. the older bowing can be passed, and the valence edge of the newer one lies 0.380 x (1 - x) higher",
      math.isclose(old, hand + 0.089 * 0.911 * (0.938 - 0.67), abs_tol=1e-9)
      and math.isclose(M.InAsSb(0.089).p["vbo"] - M.InAsSb(0.089, 77.0, 0.67, 0.0).p["vbo"], 0.38 * 0.089 * 0.911,
                       abs_tol=1e-12), f"{old:.6f} eV")


# by hand: gap 0.3897 - 0.938 x 0.1275 = 0.2701 eV, spin-orbit 0.300 eV, E_P 21.77 eV, remote part 0.85 x (-4.79)
# + 0.15 x 0.54 = -3.99, inverse mass -3.99 + 7.257 x (2 / 0.2701 + 1 / 0.5701) = 62.5
edge = dl._Edge(dl.dot_material(("InAsSb", 0.15), 1.0), 1.0, None)
near("7. edge mass of InAs0.85Sb0.15 with the measured gap", 1.0 / edge.inverse_z(edge.c), 0.0160, 0.0003, "m0")

# ------------------------------------------------------------------ 8. the switch in the engine
def plain(v):
    """A card's spec without the provenance wrappers."""
    if isinstance(v, dict):
        return v["value"] if "value" in v and "tag" in v else {k: plain(x) for k, x in v.items()}
    return v


def card(name):
    path = ROOT / "cards" / "composed" / f"{name}.yaml"
    return plain(yaml.safe_load(path.read_text(encoding="utf-8"))["design"]["composed"])


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k != "notes"}
    if isinstance(v, (list, tuple)):
        return [strip(x) for x in v]
    return v


# the card with flat disks of 25 nm (emitter) and 15 nm (injector)
base = card("example-electrical-inas-narrow")
one_band = engine.evaluate_spec(base)["scalars"]
note = ("one-hole: the dot levels are taken from a simple model with a fixed electron mass; choose calculated levels "
        "to test this dot")
check("8. one-band levels with the one-hole drive: the note says so", note in one_band["notes"])
calc = copy.deepcopy(base)
calc["material"]["params"].update(level_model="calculated", height_nm=one_band["onehole"]["height_nm"])
for T, lo, hi in ((77.0, 0.0, 0.11), (100.0, 0.0, 0.01)):
    t = time.time()
    s = engine.evaluate_spec(dict(calc, T_K=T))["scalars"]
    o = s["onehole"]
    check(f"8. calculated levels at {T:g} K: photons behind the output between {lo:g} and {hi:g}",
          lo <= s["B_first_lens"] <= hi,
          f"{s['B_first_lens']:.4f}; injector charging energy {o['U_hh_injector_meV']:.2f} meV, loading in the gate "
          f"cycle {o['gate']['loading']:.3f}, {time.time() - t:.1f} s")
    check(f"8. calculated levels at {T:g} K: the diagnostics and the note are there",
          math.isclose(o["calculated_line_nm"], s["lambda_nm"], rel_tol=1e-6) and o["sixth_to_seventh_meV"] > 0.0
          and note not in s["notes"] and any("levels of both dots are calculated" in n for n in s["notes"]),
          f"line {o['calculated_line_nm']:.1f} nm, sixth to seventh {o['sixth_to_seventh_meV']:.1f} meV, "
          f"p_target {o['p_target']:.3f}, pair {o['pair_mismatch_meV']:.1f} meV apart")

small = card("example-electrical-inas")
small["material"] = {"kind": "ingaasp_inp",
                     "params": {"level_model": "calculated", "diameter_nm": 25.0, "height_nm": 5.0}}
small["drive"]["params"]["stored"] = "2"
s = engine.evaluate_spec(small)["scalars"]
check("8. InGaAsP dot in InP with calculated levels runs in the one-hole drive with two electrons",
      s["onehole"]["host"] == "InP" and s["onehole"]["stored"] == 2 and s["onehole"]["second_to_third_meV"] > 0.0
      and math.isfinite(s["B_first_lens"]), f"photons {s['B_first_lens']:.3f}, line {s['lambda_nm']:.0f} nm")

height = dl.design_height("InAlAs", "InAs", 16.0, 77.0, 1550.0, 6)
line = dl.disk_dot("InAlAs", "InAs", height, 16.0, 77.0, 6).line_nm
check("8. the designed height gives the target line within 2 nm", abs(line - 1550.0) < 2.0,
      f"height {height:.3f} nm, line {line:.1f} nm")

s = engine.evaluate_spec(card("example-electrical-ingaasp"))["scalars"]
check("8. one-way drive: the note on the seventh hole is there",
      "one-way: the gap that keeps a seventh hole out is assumed; four-band levels of such dots show no gap there"
      in s["notes"])

# ------------------------------------------------------------------ 9. the defaults are unchanged
# The four InAs cards with the simple levels were recorded with the height as the semi-axis in the shear factor (half the
# height is right, check 12), so they are compared with that factor put back. The InAlAs cards were recorded with the
# piezoelectric constant of InAs, which is put back too.
import earlier_shear                                            # noqa: E402
from earlier_e14 import earlier_e14                              # noqa: E402

earlier_shear.put_back()
refs = json.loads((ROOT / "verify" / "data" / "disk_levels_refs.json").read_text(encoding="utf-8"))
with earlier_e14():
    for name, expected in refs.items():
        scalars = engine.evaluate_spec(card(name))["scalars"]
        got = {k: repr(strip(v)) for k, v in scalars.items() if k != "notes"}
        bad = [k for k in sorted(set(got) | set(expected)) if got.get(k) != expected.get(k)]
        check(f"9. {name}: every scalar but the notes is bit-identical to before the switch", not bad,
              f"{len(got)} scalars" + (f"; differ: {', '.join(bad)}" if bad else ""))
check("9. six electrical example cards are compared", len(refs) == 6)
earlier_shear.as_now()

# ------------------------------------------------------------------ 10. barrier masses, coupling of two dots, line drift
table = {b: (M.BINARIES[b].g1, M.BINARIES[b].g2, M.BINARIES[b].g3) for b in ("AlAs", "InAs")}
alloy = M.AlInAs(0.48)
before = dict(alloy.p)
host = dl.host_material("InAlAs")
# by hand: remote parts of AlAs and InAs averaged, plus E_P 21.31 eV over 3 (g1) or 6 (g2, g3) gaps of 1.53 eV
for name, expected in (("g1", 6.82), ("g2", 2.12), ("g3", 2.77)):
    near(f"10. barrier mass {name} of In0.52Al0.48As", host.p[name], expected, 0.03 * expected, "")
check("10. the table of materials.py is unchanged and InP keeps its numbers",
      table == {b: (M.BINARIES[b].g1, M.BINARIES[b].g2, M.BINARIES[b].g3) for b in table}
      and dict(M.AlInAs(0.48).p) == before and dict(dl.host_material("InP").p) == dict(M.binary("InP").p))
check("10. heavy-hole mass along z of the barrier stays within 1 %",
      abs(M.hh_mass_z(host) / M.hh_mass_z(alloy) - 1.0) <= 0.01, f"{M.hh_mass_z(host):.4f} vs {M.hh_mass_z(alloy):.4f}")

# the two-dot four-band program of the design notes (seventeen_a, both dots in one Hamiltonian): dot A InAsSb 0.209
# under dot B InAs, six electrons, -51 kV/cm
pair = ("InAlAs", "InAs", 3.582, 16.0, ("InAsSb", 0.209), 1.4675, 10.0, 77.0)
for barrier, expected in ((5.9, 0.253), (7.0, 0.106), (8.0, 0.0476), (9.0, 0.0211)):
    t = time.time()
    value = dl.hole_coupling(*pair, barrier, 6, -51.0)
    check(f"10. coupling at a barrier of {barrier:g} nm within a factor 1.35 of {expected:g} meV",
          expected / 1.35 <= value <= expected * 1.35,
          f"{value:.4f} meV, factor {expected / value:.2f}, {time.time() - t:.1f} s")
near_pad = dl.hole_coupling(*pair, 8.0, 6, -51.0)
wide = dl._coupling(*pair, 8.0, 6, -51.0, 2, 8.0)                  # 8 nm more barrier around both grids
check("10. a wider padding changes the coupling by less than 2 %", abs(wide / near_pad - 1.0) < 0.02,
      f"{wide / near_pad - 1.0:.1e}")
dl._coupling.cache_clear()
t = time.time()
barrier, factor = dl.barrier_for_coupling(*pair, 0.045, 6, -51.0)
seconds = time.time() - t
check("10. the barrier for 0.045 meV lies between 7.4 and 8.5 nm", 7.4 <= barrier <= 8.5, f"{barrier:.3f} nm")
check("10. one atomic layer more slows the hop 1.5 to 1.8 times", 1.5 <= factor <= 1.8, f"{factor:.3f}")
check("10. the direct solution at that barrier is within 3 % of 0.045 meV",
      abs(dl.hole_coupling(*pair, barrier, 6, -51.0) / 0.045 - 1.0) <= 0.03)
check("10. a new pair takes at most 6 s", seconds <= 6.0, f"{seconds:.2f} s")
# the main session's formula with the levels of A and B lined up (its own program, second hole of A left out): 0.0649
near("10. with one hole in A and the levels lined up the coupling at 8 nm", dl.hole_coupling(*pair, 8.0, 6, -51.0, 1),
     0.0649, 0.003, "meV")
check("10. a coupling outside the barriers of 3 to 14 nm gives None",
      dl.barrier_for_coupling(*pair, 5.0, 6, -51.0) is None and dl.barrier_for_coupling(*pair, 1e-5, 6, -51.0) is None)
drift = dl.line_drift_meV_per_K("InAlAs", "InAs", 3.582, 16.0, 77.0, 6)
# single InAs dots on InP measured from 10 to 120 K: 0.18 to 0.19 meV per K near 77 K (New J. Phys. 14, 023037, p. 11)
check("10. the line of the InAs dot moves 0.13 to 0.25 meV per K at 77 K", 0.13 <= drift <= 0.25, f"{drift:.3f}")
# by hand: the gap of InAs falls by 9.6 meV from 0 to 77 K, which adds 0.92 to the inverse mass 1 / 0.026
warm = dl._Edge(dl.dot_material("InAs", 77.0), 77.0, None)
near("10. edge mass of InAs at 77 K", 1.0 / warm.inverse_z(warm.c), 0.02539, 0.0001, "m0")

# ------------------------------------------------------------------ 11. Coulomb energies from the solved states
# Gaussian orbitals of length l in a flat sheet through the integrator: closed forms s-s = C sqrt(pi / 2) / l, and as
# shares of it s-p 3/4 and 1/4 (exchange), p-p 11/16 and 3/16, s-d 19/32 and 3/32
C = 1439.96448 / 12.5
x, w = np.polynomial.legendre.leggauss(200)
r, w = 20.0 * (x + 1.0), 20.0 * w * 20.0 * (x + 1.0)          # nodes to 40 nm, weights of r dr
l = 4.0
f = {0: math.sqrt(2.0) / l * np.exp(-r**2 / (2 * l**2)), 1: math.sqrt(2.0) * r / l**2 * np.exp(-r**2 / (2 * l**2)),
     2: r**2 / l**3 * np.exp(-r**2 / (2 * l**2))}
q, wq = dl._q_nodes()
kernel = dl._kernel(q, np.zeros(1), 1e-3, np.zeros(1), 1e-3)


def U(a, b, M=0, c=None, d=None):
    """Direct energy of the orbitals a and b; with c, d: of the transition densities a c and b d, angular number M."""
    F_a, F_b = (dl._form(q, r, (w * f[i] * f[i if j is None else j])[:, None], M) for i, j in ((a, c), (b, d)))
    return dl._coulomb_energy(wq, F_a, F_b, kernel)


def X(a, b, M):
    return U(a, a, M, b, b)


ss = U(0, 0)
for name, value, expected in (
        ("s-s over C sqrt(pi / 2) / l", ss / (C * math.sqrt(math.pi / 2) / l), 1.0),
        ("s-p direct", U(0, 1) / ss, 3 / 4), ("s-p exchange", X(0, 1, 1) / ss, 1 / 4),
        ("p-p direct", U(1, 1) / ss, 11 / 16), ("p+ p- exchange", X(1, 1, 2) / ss, 3 / 16),
        ("s-d direct", U(0, 2) / ss, 19 / 32), ("s-d exchange", X(0, 2, 2) / ss, 3 / 32),
        ("p-d mean", (U(1, 2) - (X(1, 2, 1) + X(1, 2, 3)) / 4) / ss, dl.ShellFactors().pd),
        ("d-d mean", (U(2, 2) - X(2, 2, 4) / 3) / ss, dl.ShellFactors().dd)):
    check(f"11. Gaussian orbitals, {name} = {expected:.4f} within 0.5 %", abs(value / expected - 1.0) <= 0.005,
          f"{value:.5f}")

DOT = ("InAlAs", "InAs", 3.591, 16.0)
INJ = ("InAlAs", ("InAsSb", 0.21), 5 * 0.2935, 10.0)
far = dl.pair_energies(*DOT, *INJ[1:], 77.0, 100.0)
check("11. two charges 100 nm apart attract as C / d within 1 %", all(abs(v / (C / 100.0) - 1.0) <= 0.01 for v in far),
      ", ".join(f"{v:.4f}" for v in far) + f" vs {C / 100.0:.4f}")

# U_ee, U_eh of the example dot: an own calculation of another program
d = dl.disk_dot(*DOT, 77.0, 6)
for name, value, expected, tol, unit in (("U_ee", d.U_ee_meV, 27.2, 0.04 * 27.2, "meV"),
                                         ("U_eh", d.U_eh_meV, 27.7, 0.04 * 27.7, "meV"),
                                         ("s-p mean", d.factors.sp, 0.75, 0.02, ""),
                                         ("p-p mean", d.factors.pp, 0.78, 0.02, ""),
                                         ("p electron with s hole", d.factors.hole_p, 0.875, 0.02, "")):
    near(f"11. example dot, {name}", value, expected, tol, unit, f"{value:.4f}")


def energies(refine=1, nr=dl._NR, nq=dl._NQ):
    """Every Coulomb energy of the example dot, its injector and the pair, meV."""
    out = []
    for host, dot, h, D in (DOT, INJ):
        U_ee, U_eh, U_hh, k = dl._coulomb_set(host, dl._rounded(dot), h, D, 77.0, 2, refine, nr, nq)
        out += [U_ee, U_eh, U_hh, *(U_ee * v for v in (k.sp_direct, k.sp_exchange, k.pp, k.sd_direct, k.sd_exchange,
                                                       k.pd, k.dd)), U_eh * k.hole_p, U_eh * k.hole_d]
    out += dl._pair(DOT[0], DOT[1], DOT[2], DOT[3], INJ[1], INJ[2], INJ[3], 77.0, 11.0, refine, nr, nq)
    return np.array(out)


base = energies()
moved = {name: float(np.abs(energies(**kw) - base).max())
         for name, kw in (("z cells", {"refine": 2}), ("r points", {"nr": 2 * dl._NR}), ("q points", {"nq": 2 * dl._NQ}))}
check("11. z cells, r points and q points halved: every energy moves less than 0.1 meV", max(moved.values()) < 0.1,
      ", ".join(f"{k} {v:.2g}" for k, v in moved.items()))

# ------------------------------------------------------------------ 12. shear strain of a flat disk
# A stiffness-matched inclusion with an even misfit: shear over film = (3 N - 1) / 2 with N its demagnetising factor along
# the axis. Mean over a cylinder: N = (2 / h) integral dq J1(qR)^2 (1 - exp(-q h)) / q^2; at its centre: 1 - cos of the
# half angle under which the rim is seen.
from scipy.special import j1                                    # noqa: E402


def shear_of_cylinder(R, h):
    q = (np.arange(400000) + 0.5) * 0.01 / R
    mean = 2.0 / h * float(np.sum(j1(q * R) ** 2 * (1.0 - np.exp(-q * h)) / q ** 2)) * 0.01 / R
    return (3.0 * mean - 1.0) / 2.0, (2.0 - 3.0 * 0.5 * h / math.hypot(R, 0.5 * h)) / 2.0


mean = (2.0 * shear_of_cylinder(1.0, 2.0)[0] + 1.0) / 3.0
near("12. mean demagnetising factor of a cylinder as high as wide (known: 0.312)", mean, 0.312, 0.002, "")
taken, formula = [], M.eshelby_shear_factor
for R, h in ((8.0, 3.652), (5.0, 1.4675)):
    M.eshelby_shear_factor = lambda a: taken.append(formula(a)) or taken[-1]
    dl.electron_level("InAlAs", "InAs", h, 2.0 * R, 77.0)
    dot_levels.inas_levels.cache_clear()
    dot_levels.inas_levels("InAlAs", h, 2.0 * R, 77.0)
    M.eshelby_shear_factor = formula
    low, high = shear_of_cylinder(R, h)
    check(f"12. disk {2 * R:g} nm wide, {h:g} nm high: both level programs take a shear between its mean and its centre",
          len(taken) >= 2 and all(low < s < high for s in taken),
          f"{', '.join(f'{s:.3f}' for s in taken)}; mean {low:.3f}, centre {high:.3f}")
    taken.clear()

print(f"{_N[1]}/{_N[0]} calculated-level checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
