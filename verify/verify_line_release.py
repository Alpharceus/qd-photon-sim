"""Checks of the release of the stored photon with a real gate (fsim_core/line_release.py) and of the InGaAsP source
that uses it (compose drive electrical_one_way).

The reference numbers below are typed in from separate calculations (their own many-hole diagonalisation, their own
five-state equation and their own models of the cycle), not read from the module. All are calculated; nothing was
measured. Exit 0 iff every check passes.

Run:  python verify/verify_line_release.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import line_release as lr                        # noqa: E402
from fsim_core import oneway_source as osm                      # noqa: E402
from fsim_core import swept_cavity as sc                        # noqa: E402
from fsim_core.compose import engine, ensure_loaded             # noqa: E402

ensure_loaded()
import earlier_shear                                            # noqa: E402

earlier_shear.put_back()                                        # the separate programs used these levels of the InAs dots
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


# Settings of two cards before 27 December 2026; most reference numbers below were calculated for them.
BEFORE = json.loads((ROOT / "verify" / "data" / "cards_before_27dec.json").read_text(encoding="utf-8"))


def example(name, T=77.0, **parts):
    before = name.startswith("before/")
    k = BEFORE[name[len("before/"):]] if before else yaml.safe_load(
        (ROOT / "cards" / "composed" / f"{name}.yaml").read_text(encoding="utf-8"))["design"]["composed"]
    s = {"schema": k["schema"], "solver": "auto", "T_K": T}
    for part in ("material", "structure", "drive", "setup"):
        own = {a: x if before else x["value"] for a, x in (k[part].get("params") or {}).items()}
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


PRESENT = "example-electrical-q200k-ingaasp"
CARD = "before/" + PRESENT
card = scalars(CARD)
# the clock and cavity the card had before 26 December 2026, for the reference numbers made with them
OLD = {"structure": {"kappa_ueV": 90.0},
       "drive": {"hold_ps": 70.0, "open_rise_ps": 20.0, "f_rep_MHz": 600.0, "leak_ueV": 0.2, "jitter_ps": 0.0,
                 "open_ps": 0.0, "close_ps": 0.0}}


def old_card(T=77.0, **drive):
    return scalars(CARD, T, structure=OLD["structure"], drive={**OLD["drive"], **drive})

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
_SHIFT = lr.field_shift_meV


def old_at_shift(shift):
    """The old card at hold 50 ps with the exact run at this line shift (meV). Only the exact run: the gate cycle asks
    for the shifts of whole arrays of levels and keeps the true ones."""
    lr.field_shift_meV = lambda level, *a, **k: shift if isinstance(level, float) else _SHIFT(level, *a, **k)
    try:
        return old_card(hold_ps=50.0)["oneway"]
    finally:
        lr.field_shift_meV = _SHIFT


# the line goes on exchanging with the electron while it is shifted, so this reference holds at the 8.5 meV shift of the
# exact run it was made for
stored = old_at_shift(8.5)["stored_at_open"]
check("4. stored photon at the opening 0.556 within 0.012", abs(stored - 0.556) <= 0.012, f"{stored:.4f}")
three = old_at_shift(3.0)["release"]
check("4. exact run at a 3 meV shift: overlap 0.976 within 0.01", abs(three["overlap_exact"] - 0.976) <= 0.01,
      f"{three['overlap_exact']:.4f}")

# ------------------------------------------------------------------ 5. the example and the wide line
# The reference numbers of sections 5 and 7 are for an output that closes at once, so the card is run with close_ps = 0
# there; section 9 checks the closing of 50 ps.
AT_ONCE = {"close_ps": 0.0}
card = scalars(CARD, drive=AT_ONCE)
# 0.303 before the feed of the gate cycle was set on the rising side
check("5. InGaAsP example: 0.312 photons behind the output within 3 %", abs(card["B_first_lens"] / 0.312 - 1.0) <= 0.03,
      f"{card['B_first_lens']:.4f}")
# overlaps and g2 of this section: the engine's own, with the light that leaves early through the closed output
check("5. InGaAsP example: overlap 0.966 within 0.005", abs(card["hom_I"] - 0.966) <= 0.005, f"{card['hom_I']:.4f}")
wide = scalars(CARD, material={"gamma_T_model": "inp_wide"}, drive=AT_ONCE)
check("5. InGaAsP example with inp_wide: overlap 0.931 within 0.01", abs(wide["hom_I"] - 0.931) <= 0.01,
      f"{wide['hom_I']:.4f}")
inas = scalars("example-electrical-inas-gate", material={"gamma_T_model": "inp_wide"},
               drive={"fill_ps": 1000.0, "wait_ps": 450.0})
# photons and overlap: the engine's own since the release with the gate counts the light made after the step (before:
# 0.328 and 0.879). g2 with the piezoelectric constant of InAlAs for the hop (with that of InAs: 0.123)
for label, got, want, tol in (("photons", inas["B_first_lens"], 0.370, 0.03 * 0.370), ("overlap", inas["hom_I"], 0.724, 0.005),
                              ("g2", inas["g2_0"], 0.133, 0.03 * 0.133)):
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

# ------------------------------------------------------------------ 7. late light: exact run at the true shift, one cavity line
# The reference numbers of this section were not produced by this code: independent cycle program, igap4, 26 Dec 2026.
LEAK = {"leak_ueV": 0.1, "open_rise_ps": 50.0, "jitter_ps": 2.0, "f_rep_MHz": 300.0, "close_ps": 0.0, "open_ps": 0.0}


def at(T, **drive):
    return scalars(CARD, T, drive={**LEAK, **drive})


# hold 70 ps, the clock of the old card, an output that closes at once
for T, want in ((77.0, 0.931), (100.0, 0.875), (120.0, 0.801)):
    got = at(T, hold_ps=70.0)["hom_I"]
    check(f"7. hold 70 ps at {T:g} K: overlap {want} within 0.012", abs(got - want) <= 0.012, f"{got:.4f}")
# the card: hold 90 ps, output open for 90 ps. The reference is the same program with an output that closes at once,
# because this code does not count the light of the closing. With a closing of 50 ps counted, that program gives an
# overlap of 0.958 / 0.947 / 0.934 / 0.902 at 77 / 90 / 100 / 120 K.
for T, m, p, g in ((77.0, 0.960, 0.315, 0.0079), (90.0, 0.952, 0.303, 0.0112), (100.0, 0.942, 0.288, 0.0143),
                   (120.0, 0.921, 0.247, 0.0186)):
    s = scalars(CARD, T, drive=AT_ONCE)
    check(f"7. hold 90, open 90 at {T:g} K: overlap {m} within 0.012", abs(s["hom_I"] - m) <= 0.012, f"{s['hom_I']:.4f}")
    check(f"7. hold 90, open 90 at {T:g} K: photons {p} within 15 %", abs(s["B_first_lens"] / p - 1.0) <= 0.15,
          f"{s['B_first_lens']:.4f}")
    check(f"7. hold 90, open 90 at {T:g} K: g2 {g} within a factor 2", 0.5 * g <= s["g2_0"] <= 2.0 * g,
          f"{s['g2_0']:.4f}")
# no jump of the cavity line with the hold time
runs = [at(77.0, hold_ps=h) for h in (70.0, 85.0, 100.0, 115.0)]
m, p = [s["hom_I"] for s in runs], [s["B_first_lens"] for s in runs]
check("7. holds 70, 85, 100, 115 ps at 77 K: the overlap moves by less than 0.03 per step",
      all(abs(b - a) < 0.03 for a, b in zip(m, m[1:])), ", ".join(f"{v:.4f}" for v in m))
check("7. holds 70, 85, 100, 115 ps at 77 K: the photons fall at each step, by less than 0.04",
      all(0.0 < a - b < 0.04 for a, b in zip(p, p[1:])), ", ".join(f"{v:.4f}" for v in p))
try:
    engine.evaluate_spec(example(CARD, drive={"open_ps": 50.5}))
    refused = ""
except ValueError as exc:
    refused = str(exc)
check("7. open_ps below open_rise_ps + 1 is refused with a plain message", "open_rise_ps + 1" in refused, refused)

# ------------------------------------------------------------------ 8. perfect gate and fixed refill: unchanged
# recorded from commit 3599399, before the repairs of section 7 (old card settings)
for label, T, drive, want in (("perfect gate, 77 K", 77.0, {"gate": "ideal"},
                               (0.5005016173906541, 0.9908595680271539, 0.0005705235042577227)),
                              ("perfect gate, 120 K", 120.0, {"gate": "ideal"},
                               (0.3654016933183197, 0.9885180506321705, 0.002873272382498553)),
                              ("fixed refill time, real gate, 77 K", 77.0, {"refill_model": "fixed"},
                               (0.4153173716355263, 0.9744275737561854, 0.006335740903488745))):
    s = old_card(T, **drive)
    got = (s["n_ph"], s["hom_I"], s["g2_0"])
    check(f"8. {label}: n_ph, overlap and g2 as before", all(abs(a - b) <= 1e-12 for a, b in zip(got, want)),
          ", ".join(f"{v:.12f}" for v in got))

# ------------------------------------------------------------------ 9. the light of the closing output
# 9a: n_ph, overlap and g2 with close_ps = 0. First recorded before the closing was followed; again on 27 Dec 2026, since
# the light of the removal counts against the overlap and, at 77 K, the feed of the gate cycle is set on the rising side
# (before: photons 0.330810, overlaps 0.966218, 0.959243, 0.950178, 0.925065, 0.930317, g2 at 77 K 0.006005)
for label, T, material, want in (
        ("77 K", 77.0, {},
         (0.3412008325179482, 0.9650419248599278, 0.011873561800099259)),
        ("90 K", 90.0, {},
         (0.3234036193148167, 0.9565777339696727, 0.015491386063961657)),
        ("100 K", 100.0, {},
         (0.30274681023647587, 0.9468627581453006, 0.019494320428801434)),
        ("120 K", 120.0, {},
         (0.2474766518440602, 0.9219297098417181, 0.025285494336490837)),
        ("77 K, inp_wide", 77.0, {"gamma_T_model": "inp_wide"},
         (0.31545611353295216, 0.9252032006360874, 0.015632369424085146)),):
    s = scalars(CARD, T, material=material, drive=AT_ONCE)
    got = (s["n_ph"], s["hom_I"], s["g2_0"])
    check(f"9a. close_ps = 0 at {label}: n_ph, overlap and g2 as before", all(abs(a - b) <= 1e-12 for a, b in zip(got, want)),
          ", ".join(f"{v:.12f}" for v in got))

# 9b: the exact run: light out + lost inside + lost from the dot + not injected + left = light made
_RUNS = []
_RUN = osm.run_source


def _keep(*a, **k):
    _RUNS.append(_RUN(*a, **k))
    return _RUNS[-1]


osm.run_source = _keep
for T in (77.0, 120.0):
    s = scalars(CARD, T, drive={"close_ps": 50.0})
    r = _RUNS[-1]
    total = r.photons + r.lost_inside + r.lost_electron + r.not_injected + r.left_at_end
    check(f"9b. {T:g} K: out, lost and left add up to the light made within 1e-3", abs(total - r.p_loaded) <= 1e-3,
          f"out {r.photons:.4f} + lost {r.lost_inside:.4f} + {r.lost_electron:.4f} + {r.not_injected:.4f} + left "
          f"{r.left_at_end:.4f} = {total:.5f}, made {r.p_loaded:.5f}")
    share = s["oneway"]["release"]["next"]
    check(f"9b. {T:g} K: the next-cycle share is at most the photon left in the cavity over the light out",
          0.0 < share <= r.left_at_end / r.photons, f"{share:.2e}, left {r.left_at_end:.4f}")
osm.run_source = _RUN

# 9c: half the time step of the exact run (0.2 ps) and of the model
coarse = scalars(CARD, drive={"close_ps": 50.0})
_BATH, _DT = sc.bath, lr._DT_PS
sc.bath = lambda *a, **k: _BATH(*a, **{**k, "dt_ps": k["dt_ps"] / 2.0})
lr._DT_PS = _DT / 2.0
fine = scalars(CARD, drive={"close_ps": 50.0})
sc.bath, lr._DT_PS = _BATH, _DT
check("9c. 77 K: half the time step changes the overlap by under 0.003",
      0.0 < abs(fine["hom_I"] - coarse["hom_I"]) < 0.003, f"{coarse['hom_I']:.5f} and {fine['hom_I']:.5f}")

# 9d: the independent program (.workers/set/gate/opus_igap_close.py, output closing in 50 ps, card clock)
for T, want in ((77.0, 0.958), (90.0, 0.947), (100.0, 0.934), (120.0, 0.902)):
    got = scalars(CARD, T, drive={"close_ps": 50.0})["hom_I"]
    check(f"9d. closing 50 ps at {T:g} K: overlap {want} within 0.012", abs(got - want) <= 0.012, f"{got:.4f}")

# ------------------------------------------------------------------ 10. a long line shift, light of the removal
def exact_run(**drive):
    osm.run_source = _keep
    s = scalars(CARD, drive=drive)
    osm.run_source = _RUN
    return s, _RUNS[-1]


s20, r20 = exact_run(shift_ps=20.0)
s400, r400 = exact_run(shift_ps=400.0)
check("10. a shift of 400 ps: the chosen window and its closing end at the same time as with 20 ps",
      r400.t_ps[-1] == r20.t_ps[-1], f"{r20.t_ps[-1]:.1f} and {r400.t_ps[-1]:.1f} ps")
_, a20 = exact_run(shift_ps=20.0, open_ps=0.0, close_ps=0.0)
_, a400 = exact_run(shift_ps=400.0, open_ps=0.0, close_ps=0.0)
check("10. without a chosen window the run still waits for the shift", a400.t_ps[-1] > a20.t_ps[-1] + 100.0,
      f"{a20.t_ps[-1]:.1f} and {a400.t_ps[-1]:.1f} ps")

g = scalars(CARD)["oneway"]["gate"]
check("10. the card: more than 1e-4 of the light leaves in the removal and is counted against the overlap",
      1e-4 < g["removal"] < 3e-3, f"{g['removal']:.2e}")
none = scalars(CARD, drive={"removal_ps": 0.0})["oneway"]["gate"]
check("10. without a removal phase there is no light of the removal", none["removal"] == 0.0, f"{none['removal']:.2e}")

# ------------------------------------------------------------------ 11. the InGaAsP clock without a wait
# The second cycle program (27 Dec 2026, a program of its own) for the clock without a wait (fill 94 meV, hold 91 ps), with
# the noise of the hole layer and a closed loss of 5.0 ueV, so the settings with that loss are used. At 120 K its line is 0.17 meV wide, narrower than the law of the card: wider limits there
for T, m, p, g_, dm, dp in ((77.0, 0.973, 0.341, 0.005, 0.012, 0.05), (90.0, 0.967, 0.336, 0.008, 0.012, 0.05),
                            (100.0, 0.960, 0.329, 0.009, 0.012, 0.05), (120.0, 0.942, 0.312, 0.014, 0.02, 0.12)):
    s = scalars(CARD + ", 27 Dec", T)
    check(f"11. settings of 27 Dec at {T:g} K: overlap {m} within {dm}", abs(s["hom_I"] - m) <= dm, f"{s['hom_I']:.4f}")
    check(f"11. settings of 27 Dec at {T:g} K: photons {p} within {100 * dp:.0f} %", abs(s["B_first_lens"] / p - 1.0) <= dp,
          f"{s['B_first_lens']:.4f}")
    check(f"11. settings of 27 Dec at {T:g} K: g2 {g_} within a factor 2", 0.5 * g_ <= s["g2_0"] <= 2.0 * g_, f"{s['g2_0']:.4f}")

print(f"{_N[1]}/{_N[0]} checks passed")
sys.exit(0 if _N[0] == _N[1] else 1)
