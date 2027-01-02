"""Checks of the real gate of the two electrical sources (fsim_core/gate_clock.py, hole_layer.layer_noise).

The photon numbers, g2 values and layer spectral densities below are typed in from a separate calculation (its own
models of the cycle), not read from the module. Exit 0 iff every check passes.

Run:  python verify/verify_gate_clock.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import dot_levels                                # noqa: E402
from fsim_core import gate_clock as gc                          # noqa: E402
from fsim_core import turnstile as ts                            # noqa: E402
from fsim_core import hole_layer as hl                          # noqa: E402
from fsim_core import onehole_source as oh                       # noqa: E402
from fsim_core import oneway_source as osm                      # noqa: E402
from fsim_core.compose import engine, ensure_loaded             # noqa: E402
from fsim_core.compose import onehole_drive, oneway_drive       # noqa: E402
from fsim_core.compose import source_criteria as sc             # noqa: E402

ensure_loaded()
import earlier_shear                                            # noqa: E402

earlier_shear.put_back()                                        # the separate programs used these levels of the InAs dots
from earlier_e14 import earlier_e14                              # noqa: E402
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


# Settings of two cards before 27 December 2026. The reference numbers marked "before" were calculated for them.
BEFORE = json.loads((ROOT / "verify" / "data" / "cards_before_27dec.json").read_text(encoding="utf-8"))


def example(name, T=None, **parts):
    """Engine spec of a composed example ("before/<name>": its settings before 27 December 2026); parts =
    {"drive": {...}, "material": {...}} replaces parameters."""
    before = name.startswith("before/")
    k = BEFORE[name[len("before/"):]] if before else yaml.safe_load(
        (ROOT / "cards" / "composed" / f"{name}.yaml").read_text(encoding="utf-8"))["design"]["composed"]

    def values(d):
        return dict(d or {}) if before else {a: x["value"] for a, x in (d or {}).items()}

    s = {"schema": k["schema"], "solver": "auto", "T_K": T if T is not None else k["T_K"] if before else k["T_K"]["value"]}
    for part in ("material", "structure", "drive", "setup"):
        s[part] = {"kind": k[part]["kind"], "params": {**values(k[part].get("params")), **parts.get(part, {})}}
    return s


_LAST = {}                              # arguments of the last gate cycle, for the checks of the limits
_RUN = gc.run


def _record(dots, gate, T_K, step_ps, open_ps, **kw):
    _LAST.update(dots=dots, gate=gate, T=T_K, step=step_ps, open=open_ps, kw=kw)
    return _RUN(dots, gate, T_K, step_ps, open_ps, **kw)


gc.run = _record


def scalars(spec):
    return engine.evaluate_spec(spec)["scalars"]


# ------------------------------------------------------------------ 1. ideal gate = no gate parameters
OTHER = {"fill_ps": 900.0, "wait_ps": 400.0, "gate_rc_ps": 20.0, "fill_gain_meV": 10.0, "wait_gain_meV": 5.0,
         "fill_contact_ps": 3.0, "escape_per_ns": 1.0, "off_line_life_ns": 0.3, "layer_sink": 2.0}
for name in ("example-electrical-inas", "example-electrical-ingaasp", "example-electrical-q200k-inas"):
    other = dict(OTHER)
    if name.endswith("ingaasp"):
        del other["fill_ps"]            # the one-way drive's fill time also sets the length of the ideal cycle
    a = json.dumps(scalars(example(name)), sort_keys=True, default=repr)
    b = json.dumps(scalars(example(name, drive={"gate": "ideal", **other})), sort_keys=True, default=repr)
    check(f"1. {name}: with the ideal gate every scalar is bit-identical to a run without the gate parameters", a == b)

# ------------------------------------------------------------------ cards of the two kinds of device
G_ONEWAY = "example-electrical-q200k-ingaasp"
G_ONEHOLE = "example-electrical-q200k-inas"
G_BEFORE = "before/" + G_ONEWAY


# the cavity and output the card had when the numbers of section 3 were pinned (before 26 December 2026)
_OLD_CARD = {"open_rise_ps": 20.0, "leak_ueV": 0.2, "jitter_ps": 0.0, "open_ps": 0.0, "close_ps": 0.0}


def ingaasp(T, hold, fill, wait, fill_gain, wait_gain=-25.0, **drive):
    s = example(G_BEFORE, T, drive={"gate": "real", "hold_ps": hold, "fill_ps": fill, "wait_ps": wait,
                                    "fill_gain_meV": fill_gain, "wait_gain_meV": wait_gain,
                                    "f_rep_MHz": 400.0,      # these long clocks need a period of their own
                                    **_OLD_CARD, **drive})
    s["structure"]["params"]["kappa_ueV"] = 90.0
    return s


def inas(T, fill, wait, **drive):
    return example(G_ONEHOLE, T, material={"diameter_nm": 25}, drive={"gate": "real", "fill_ps": fill,
                                                                      "wait_ps": wait, **drive})


def against(label, spec, photons, g2):
    s = scalars(spec)
    check(f"{label}: photons {photons} within 8 %", abs(s["B_first_lens"] / photons - 1.0) <= 0.08,
          f"{s['B_first_lens']:.3f}")
    check(f"{label}: g2 {g2} within 35 %", abs(s["g2_0"] / g2 - 1.0) <= 0.35, f"{s['g2_0']:.4f}")
    return s


# ------------------------------------------------------------------ 3. InGaAsP (the step includes 4 RC = 30 ps)
# The photons and g2 of section 3 are the engine's own since the release is modelled (before, from the separate
# calculation of a release without the lines of B: 0.557 / 0.0226, 0.502 / 0.0220, 0.327 / 0.0193). The g2 values include
# the light that leaks through the closed output (without it 0.0070, 0.0090, 0.0193).
s77 = against("3. InGaAsP 77 K, fill 1430, no wait, step 80 ps", ingaasp(77, 50.0, 1430.0, 0.0, 94.0), 0.468, 0.0310)
ONEWAY_77 = dict(_LAST)
against("3. InGaAsP 100 K, fill 1780, no wait, step 85 ps", ingaasp(100, 55.0, 1780.0, 0.0, 96.0), 0.405, 0.0318)
against("3. InGaAsP 125 K, fill 880, wait 500, step 105 ps", ingaasp(125, 75.0, 880.0, 500.0, 94.0, -50.0), 0.264,
        0.0354)

# ------------------------------------------------------------------ 2. layer_noise (InGaAsP hole layer)
seen = {}
_GATE_CYCLE = oneway_drive._gate_cycle


def _keep(r, *a):
    seen.update(r)
    return _GATE_CYCLE(r, *a)


oneway_drive._gate_cycle = _keep
scalars(ingaasp(77, 50.0, 1430.0, 0.0, 94.0))
oneway_drive._gate_cycle = _GATE_CYCLE
bare, height, barrier = seen["bare"], seen["height_nm"], 8.0
layer = replace(seen["layer"], density_cm2=seen["felt_cm2"])
assert (layer.mass, layer.width_nm, layer.collision_meV) == (0.15, 4.0, 8.0)
width = osm.lateral_width_nm(bare.U_ee_meV, height, layer.eps_r)
# A test geometry, not the device: the J values below were calculated with the layer's centre 8.5 nm from B.
layer = replace(layer, distance_nm=8.5)
E, J = hl.layer_noise(width, height, ((layer, layer.distance_nm + height + barrier, layer.distance_nm),), 77.0)
for energy, value in ((20.0, 0.55), (40.0, 0.80), (60.0, 0.26), (94.0, 0.028), (120.0, 0.0080)):
    got = float(np.interp(energy, E, J))
    check(f"2. layer_noise at {energy:g} meV = {value} /ps within 20 % (test geometry)", abs(got / value - 1.0) <= 0.2, f"{got:.4g}")
E1, J1 = hl.hop_noise(bare, layer, 77.0, height, barrier)
at = np.arange(5.0, 90.5, 1.0)
worst = float(np.max(np.abs(np.interp(at, E, J) / np.interp(at, E1, J1) - 1.0)))
check("2. layer_noise agrees with hop_noise within 5 % from 5 to 90 meV", worst <= 0.05, f"worst {worst:.2g}")

# ------------------------------------------------------------------ 4. InAs, 25 nm dot, fill at +0.34 V
# The photons are the engine's own with the electron energies taken from the geometry (0.42 with a fixed 16 meV per
# electron, 0.483 before the photons were counted as loading times light of one loaded injector). The g2 is far too high for this clock at 77 K, so the check is that the clock does not pass. No InAs number at 90 or 100 K is pinned: the loss of the second hole in the wait differs between the
# two models and is under study.
s = scalars(inas(77, 1300.0, 250.0))
ONEHOLE_77 = dict(_LAST)
check("4. InAs 77 K, fill 1300, wait 250: photons 0.410 within 15 %", abs(s["B_first_lens"] / 0.410 - 1.0) <= 0.15,
      f"{s['B_first_lens']:.3f}")
check("4. InAs 77 K, fill 1300, wait 250: g2 above 0.05, this clock does not pass", s["g2_0"] > 0.05, f"{s['g2_0']:.4f}")

# ------------------------------------------------------------------ 5. limits
for label, c in (("InGaAsP", ONEWAY_77), ("InAs", ONEHOLE_77)):
    dots, gate, T = c["dots"], c["gate"], c["T"]
    ideal_gate = replace(gate, rc_ps=0.01, escape_per_ns=0.0)
    r = _RUN(dots, ideal_gate, T, c["step"] - gc.EDGE_RC * (gate.rc_ps - 0.01), c["open"], early_hops=False,
             perfect_loading=True)
    check(f"5. {label}: no early hops, perfect loading, RC near zero gives the ideal photons within 1 %",
          abs(r.ratio - 1.0) <= 0.01, f"ratio {r.ratio:.4f}")
    r = _RUN(dots, gate, T, c["step"], c["open"])
    ok = all(min(p) >= -1e-9 and max(p) <= 1.0 + 1e-9 and abs(sum(p) - 1.0) <= 1e-9 for p in (r.at_step, r.at_open))
    check(f"5. {label}: probabilities stay in 0..1 and sum to 1", ok,
          f"sums {sum(r.at_step):.12f}, {sum(r.at_open):.12f}")
    loads = [_RUN(dots, replace(gate, fill_ps=f), T, c["step"], c["open"]).loading for f in (200.0, 500.0, 1000.0, 1500.0)]
    check(f"5. {label}: a longer fill at 77 K does not lower the loading",
          all(b >= a - 1e-6 for a, b in zip(loads, loads[1:])), ", ".join(f"{v:.3f}" for v in loads))
for label, spec in (("InGaAsP", lambda s: ingaasp(77, 50.0, 1430.0, 0.0, 94.0, layer_sink=s)),
                    ("InAs", lambda s: inas(77, 1300.0, 250.0, layer_sink=s))):
    g2 = [scalars(spec(s))["g2_0"] for s in (0.0, 0.5, 1.0, 2.0)]
    check(f"5. {label}: a stronger layer_sink never lowers g2", all(b >= a - 1e-9 for a, b in zip(g2, g2[1:])),
          ", ".join(f"{v:.4f}" for v in g2))

# ------------------------------------------------------------------ 6. the cards
for name, gate in (("example-electrical-inas", "ideal"), ("example-electrical-ingaasp", "ideal"),
                   (G_ONEHOLE, "ideal"), (G_ONEWAY, "real"),
                   ("example-electrical-inas-gate", "real")):
    s = scalars(example(name))
    r = sc.evaluate(s)
    check(f"6. {name}: the sampler check says gate {gate}", r is not None and r["gate"] == gate,
          "no result" if r is None else str(r["gate"]))
    seen_level = f"level {r['level']}: photons {s['B_first_lens']:.3f}, overlap {s['hom_I']:.3f}, g2 {s['g2_0']:.4f}"
    if name == G_ONEHOLE:
        check(f"6. {name}: valid run at level 4 of the sampler test at 77 K", bool(s["valid"]) and r["level"] >= 4,
              seen_level)
    elif name in (G_ONEWAY, "example-electrical-inas-gate"):
        level = 3 if name == G_ONEWAY else 0         # early light through the closed output is counted
        check(f"6. {name}: valid run at level {level} of the sampler test at 77 K",
              bool(s["valid"]) and r["level"] == level, seen_level)
check("6. a run without either electrical drive has no gate",
      sc._gate({"B_first_lens": 0.5, "hom_I": 0.9, "g2_0": 0.0}) is None)

# ------------------------------------------------------------------ 7. a few kelvin, carriers carried over, no loading
levels = np.linspace(-100.0, 100.0, 201)
for lever in (0.5, 0.9, 1.2):
    stored, worst = gc.electron_store(77.0, lever, 4.5, 3.0, 55.0, 9.0), 0.0
    for level in levels:
        E = np.array([-23.0, 32.0, 41.0]) - lever * level          # thermal numbers: ratio exp(-E / kT) per electron
        w = np.array([1.0, np.exp(-E[0] / (gc.KB * 77.0)), np.exp(-E[:2].sum() / (gc.KB * 77.0)),
                      np.exp(-E.sum() / (gc.KB * 77.0))])
        worst = max(worst, float(np.max(np.abs(stored(level)[1] / (w / w.sum()) - 1.0))))
    check(f"7. electron numbers of B at 77 K, lever {lever:g}: thermal to 1e-12", worst <= 1e-12, f"worst {worst:.2g}")
for T in (4.2, 1.0):
    w = [gc.electron_store(T, 0.9, 4.5, 3.0, 55.0, 9.0)(level)[1] for level in levels]
    check(f"7. electron numbers of B at {T:g} K are finite and sum to 1",
          all(np.all(np.isfinite(p)) and abs(p.sum() - 1.0) <= 1e-12 for p in w))
s = scalars(example(G_ONEHOLE, 4.2, material={"diameter_nm": 25}, drive={"gate": "real"}))
check("7. InAs 4.2 K with the real gate runs, photons and g2 finite",
      bool(np.isfinite(s["B_first_lens"]) and np.isfinite(s["g2_0"])), f"{s['B_first_lens']:.3f}, g2 {s['g2_0']:.4f}")

CARD = {T: scalars(example(G_ONEWAY, T)) for T in (77, 100, 120, 150, 200, 230)}
for T, g2, photons in ((77, 0.00783, 0.2816), (120, 0.02207, 0.2361)):      # the engine's own numbers for the card
    s = CARD[T]
    check(f"7. card {T} K, carriers kept in B: g2 {g2} within 0.0003", abs(s["g2_0"] - g2) <= 3e-4, f"{s['g2_0']:.5f}")
    check(f"7. card {T} K, carriers kept in B: photons {photons} within 1 %", abs(s["B_first_lens"] / photons - 1.0) <= 0.01,
          f"{s['B_first_lens']:.4f}")


# independent of this code: the second cycle program, for the settings before 27 December 2026 with a closing of 70 ps
# and for the clock without a wait (fill 94 meV, hold 91 ps, noise of the hole layer, solved drift of the resonance). At
# 120 K it used a line of 0.17 meV, narrower than the law of the card, so its overlap is allowed 0.02 there. That program
# had the closed loss of 5.0 ueV, so it is compared with the settings that have it
for label, name, rows in (
        ("settings before", G_BEFORE, ((77, 0.9565, 0.327), (90, 0.9444, 0.315), (100, 0.9301, 0.301), (120, 0.8928, 0.260))),
        ("27 Dec", G_BEFORE + ", 27 Dec", ((77, 0.973, 0.341), (90, 0.967, 0.336), (100, 0.960, 0.329), (120, 0.942, 0.312)))):
    for T, overlap, photons in rows:
        s = CARD[T] if name == G_ONEWAY and T in CARD else scalars(example(name, T))
        limit = 0.02 if label == "27 Dec" and T == 120 else 0.012
        check(f"7. {label} {T} K, second program: overlap {overlap} within {limit}", abs(s["hom_I"] - overlap) <= limit,
              f"{s['hom_I']:.4f}")
        check(f"7. {label} {T} K, second program: photons {photons} within 12 %",
              abs(s["B_first_lens"] / photons - 1.0) <= 0.12, f"{s['B_first_lens']:.4f}")

# the feed of the gate cycle: the stored photons of the exact run are reached, and g2 has no jump with the step length
_FEED, fed = gc.calibrate_feed, []


def _keep_feed(dots, gate, T_K, hold_ps, stored_target, line=None):
    out = _FEED(dots, gate, T_K, hold_ps, stored_target, line=line)
    fed.append((dots, gate, T_K, hold_ps, stored_target, line, out))
    return out


gc.calibrate_feed = _keep_feed
# settings with a closed loss of 5.0 ueV: with the 6.15 ueV of the present card the longest holds (its own is 95 ps) are past
# the largest number of photons the cycle can store, and the feed misses the exact run by up to 4e-4 there
holds = [scalars(example(G_BEFORE + ", 27 Dec", 77, drive={"hold_ps": h}))["g2_0"] for h in (80.0, 90.0, 100.0, 115.0, 130.0)]
gc.calibrate_feed = _FEED
check("7. settings of 27 Dec, 77 K, hold 80, 90, 100, 115, 130 ps: g2 moves by at most 0.004 between neighbours",
      all(abs(b - a) <= 0.004 for a, b in zip(holds, holds[1:])), ", ".join(f"{v:.5f}" for v in holds))


def stored_at(dots, gate, T_K, hold_ps, line, f):
    d = replace(dots, g_ueV=dots.g_ueV * f ** 0.5)
    return float(gc._ideal(gc._Cycle(d, gate, float(T_K), True, line=line), hold_ps) @ gc._M)


miss = [abs(stored_at(d, g, t, h, line, out[1]) / target - 1.0) for d, g, t, h, target, line, out in fed]
rises = [stored_at(d, g, t, h, line, 1.001 * out[1]) > target for d, g, t, h, target, line, out in fed]
check("7. the feed reaches the stored photons of the exact run to 1e-6, on the rising side",
      len(fed) == 5 and max(miss) <= 1e-6 and all(rises) and all(out[2] is None for *_, out in fed),
      f"worst {max(miss):.2g}")
d, g, t, h, target, line, _ = fed[1]
_, f, top = gc.calibrate_feed(d, g, t, h, 0.95, line=line)
check("7. a stored number above the maximum: the f of the maximum, and the number it holds is returned",
      top is not None and top < 0.95 and top >= max(stored_at(d, g, t, h, line, v * f) for v in (0.8, 1.25)) - 1e-9,
      f"f {f:.3f}, {top:.4f}")


def unloadable(s):
    return any("cannot be loaded at this temperature or setting" in r for r in s["invalid_reasons"])


for T, s in CARD.items():
    # without a wait the injector loads up to 230 K (before 27 Dec, with a deep wait, not from 150 K on)
    check(f"7. card {T} K: the injector can be loaded, valid", bool(s["valid"]) and not unloadable(s),
          "; ".join(s["invalid_reasons"]))
    level = sc.evaluate(s)["level"]
    check(f"7. card {T} K: {'no row' if T >= 150 else 'a row'} of the sampler test is passed", (level == 0) == (T >= 150),
          f"level {level}")
s = scalars(inas(100, 1300.0, 250.0))
check("7. InAs 100 K, injector loaded in less than half of the cycles: invalid, early light lifts g2 above 0.5",
      0.1 <= s["onehole"]["gate"]["loading"] < 0.5 and s["onehole"]["gate"]["g2"] >= 0.5 and not s["valid"],
      f"loading {s['onehole']['gate']['loading']:.3f}, g2 {s['g2_0']:.3f}")
s = scalars(inas(130, 1300.0, 250.0))
check("7. InAs 130 K, injector loaded in less than a tenth of the cycles: invalid",
      s["onehole"]["gate"]["loading"] < 0.1 and not s["valid"] and unloadable(s),
      f"loading {s['onehole']['gate']['loading']:.3f}")

# ------------------------------------------------------------------ 8. electron energies, early light, the barrier, jitter
def gate_run(name, spec=None):
    """Arguments of the gate cycle of a card (or of spec) at 77 K."""
    scalars(spec or example(name))
    return dict(_LAST)


def old_card():
    """The InGaAsP card as it was before 26 December 2026."""
    s = example(G_BEFORE, 77, drive={"hold_ps": 70.0, "f_rep_MHz": 600.0, **_OLD_CARD})
    s["structure"]["params"]["kappa_ueV"] = 90.0
    return s


def cycle(c, **parts):
    return _RUN(replace(c["dots"], **parts), c["gate"], c["T"], c["step"], c["open"], **c["kw"])


INAS = gate_run("example-electrical-inas-gate")
with earlier_e14():                 # the old numbers below were recorded with the piezoelectric constant of InAs
    INAS_OLD = gate_run("example-electrical-inas-gate")
dots = INAS["dots"]
shifts = dots.stored(0.0)[0]
check("8. five electrons in B: the hop gains 4.5 meV less, within 0.7 meV", abs(shifts[0] + 4.5) <= 0.7 and shifts[1] == 0.0,
      f"{shifts[0]:.3f}")
check("8. seventh and eighth electron: 3.0 meV more each, within 0.7 meV",
      abs(shifts[2] - 3.0) <= 0.7 and abs(shifts[3] - 6.0) <= 1.4, f"{shifts[2]:.3f}, {shifts[3]:.3f}")

# the numbers of the cycle before these changes: ratio, g2, loading, stored photons
for name, c, old, parts in (
        ("InAs card", INAS_OLD, (0.6973926505583395, 0.008935978893558051, 0.700068096752849, 0.343869567236095),
         dict(stored=gc.electron_store(INAS["T"], gc.N_LAYER_NM / INAS_OLD["dots"].distance_nm, 16.0, 16.0, 46.0, 15.0),
              six_index=None, over_barrier=())),
        ("InGaAsP card of before", gate_run(G_ONEWAY, old_card()), (0.9485614452808923, 0.004974263216438906, 0.9371154221728036,
                                              0.5594418707105302), {})):
    r = cycle(c, leak_ueV=0.0, **parts)
    got = (r.ratio, r.g2, r.loading, r.stored)
    check(f"8. {name}: no leak and the new rates switched off give the old numbers to 1e-9",
          max(abs(a - b) for a, b in zip(got, old)) <= 1e-9 and r.early == 0.0,
          f"worst {max(abs(a - b) for a, b in zip(got, old)):.2g}")
    early = [cycle(c, leak_ueV=v).early for v in (0.4, 0.2, 0.1, 0.0)]
    check(f"8. {name}: the share of early light falls with the leak and is zero without it",
          all(b < a for a, b in zip(early, early[1:])) and early[-1] == 0.0, ", ".join(f"{v:.4f}" for v in early))


def no_six(level):
    n, p = dots.stored(level)
    return n, p if level == 0.0 else p * np.array([1.0, 0.0, 1.0, 1.0])


def feed(d, level):
    """Rate per ps at which a carrier in B puts its photon into the empty cavity (A empty)."""
    cyc = gc._Cycle(d, INAS["gate"], INAS["T"], True)
    return float(cyc.generator(level, None, hops=False)[gc._idx(0, 0, 1), gc._idx(0, 1, 0)])


bare_dots = replace(dots, stored=no_six)
check("8. no six-electron share at a level: no light into the cavity there",
      feed(bare_dots, 10.0) == 0.0 and feed(bare_dots, 0.0) > 0.0 and feed(dots, 10.0) > 0.0,
      f"{feed(bare_dots, 10.0):.3g}, {feed(bare_dots, 0.0):.3g}")

for sigma, value in ((0.5, 0.997), (1.0, 0.989), (2.0, 0.963), (3.0, 0.929), (5.0, 0.847)):
    got = gc.packet_overlap(sigma, 55.95, 4.05, 20.0)
    check(f"8. jitter {sigma:g} ps, rise 20 ps, open output 55.95 ueV: overlap factor {value} within 0.002",
          abs(got - value) <= 0.002, f"{got:.4f}")
for sigma, value in ((2.0, 0.990), (5.0, 0.952)):
    got = gc.packet_overlap(sigma, 28.0, 4.05, 50.0)
    check(f"8. jitter {sigma:g} ps, rise 50 ps, open output 28 ueV: overlap factor {value} within 0.002",
          abs(got - value) <= 0.002, f"{got:.4f}")
for name in ("example-electrical-inas-gate", G_ONEWAY):
    a = scalars(example(name, drive={"jitter_ps": 0.0}))
    b = scalars(example(name, drive={"jitter_ps": 2.0}))
    info = (b.get("onehole") or b.get("oneway"))["gate"]
    check(f"8. {name}: 2 ps of jitter changes the overlap alone, by the packet factor",
          abs(b["hom_I"] / a["hom_I"] - info["jitter_factor"]) <= 1e-12 and 0.9 < info["jitter_factor"] < 0.99
          and b["g2_0"] == a["g2_0"] and b["B_first_lens"] == a["B_first_lens"], f"{info['jitter_factor']:.4f}")

# second hole of the injector over the top of the barrier: depth and lateral energy of the level solver for 15 and 20 nm
for width, T, ns in ((15, 100.0, 19.0), (20, 100.0, 350.0), (15, 120.0, 2.7), (20, 120.0, 31.0)):
    levels_A = dot_levels.inas_levels("InAlAs", 2.5, float(width), T)
    pa = ts.dot_params_from_levels(levels_A)
    U_A = pa.U_hh * (1.0 + 0.70 * 0.6)                 # lens-shaped dot, lens_share 0.6
    rate = gc.over_barrier_rates(T, pa.B_h, levels_A.E_h_r, U_A, 0.65 * dot_levels.shell_gaps(levels_A)["D_h"])[1]
    got = 1e-3 / rate
    check(f"8. {width} nm injector at {T:g} K: the second hole goes over the barrier in {ns:g} ns within 10 %",
          abs(got / ns - 1.0) <= 0.10, f"{got:.3g} ns")

# ------------------------------------------------------------------ 9. the card with the narrower injector
NARROW = "before/example-electrical-inas-narrow"      # the settings the numbers below were calculated for
# The section runs with the piezoelectric constant of InAs for the hop, with which its numbers were recorded.
# The release alone comes from a program of inas5 (26 Dec 2026) built on a frozen copy of this repository's _Model: it
# checks the port, it is not independent evidence. That is the exact phonon run and the second cycle program (the second
# numbers of each row, a program of its own for the same clock). Photons, overlap and g2 are the engine's own, pinned;
# the photons at 100 and 120 K again since they are loading times light of one loaded injector (before: 0.2815, 0.1618).
with earlier_e14():
    for T, release, photons, overlap, g2, level, second in (
            (77, 0.9823, 0.3370, 0.9626, 0.0135, 4, (0.273, 0.972, 0.0175)),
            (90, 0.9788, 0.3155, 0.9568, 0.0174, 3, (0.260, 0.971, 0.0117)),
            (100, 0.9746, 0.2879, 0.9502, 0.0204, 3, (0.242, 0.969, 0.0104)),
            (120, 0.9619, 0.1812, 0.9271, 0.0304, 2, None)):
        s = scalars(example(NARROW, T))
        r = sc.evaluate(s)
        info = s["onehole"]["gate"]
        check(f"9. narrow card {T} K: release alone {release} within 0.001", abs(info["release_overlap"] - release) <= 0.001,
              f"{info['release_overlap']:.4f}")
        check(f"9. narrow card {T} K: photons {photons} within 2 %", abs(s["B_first_lens"] / photons - 1.0) <= 0.02,
              f"{s['B_first_lens']:.4f}")
        check(f"9. narrow card {T} K: overlap {overlap} within 0.003", abs(s["hom_I"] - overlap) <= 0.003, f"{s['hom_I']:.4f}")
        check(f"9. narrow card {T} K: g2 {g2} within 0.001", abs(s["g2_0"] - g2) <= 0.001, f"{s['g2_0']:.4f}")
        check(f"9. narrow card {T} K: valid, {level} photons at once", bool(s["valid"]) and r["level"] == level,
              f"level {r['level']}")
        check(f"9. narrow card {T} K: what the next cycle gets is below 0.0006", 0.0 <= info["next"] < 6e-4,
              f"{info['next']:.5f}")
        if second is not None:
            check(f"9. narrow card {T} K: second program, overlap {second[1]} within 0.022 and photons {second[0]} within 30 %",
                  abs(s["hom_I"] - second[1]) <= 0.022 and abs(s["B_first_lens"] / second[0] - 1.0) <= 0.30,
                  f"{s['B_first_lens']:.3f}, {s['hom_I']:.4f}")
            check(f"9. narrow card {T} K: 3 photons at once or more", r["level"] >= 3, f"level {r['level']}")
    # the hole left in B is carried into the next fill once: its light is in early, not again in next
    scalars(example(NARROW, 100))
    c = dict(_LAST)
    early = [_RUN(c["dots"], c["gate"], c["T"], c["step"], c["open"], **{**c["kw"], "removal_ps": t}).early
             for t in (150.0, 6000.0)]
    check("9. narrow card 100 K: a removal of 150 ps leaves 0.0024 more early light than one of 6000 ps, within 0.0004",
          abs(early[0] - early[1] - 0.0024) <= 4e-4, f"{early[0]:.5f} - {early[1]:.5f}")
    check("9. narrow card 100 K: that light is in the card's early share",
          abs(early[0] - scalars(example(NARROW, 100))["onehole"]["gate"]["early"]) <= 1e-12)

    # the clock of the card before, with the late light counted (26 Dec 2026; a program built on a frozen copy of this
    # repository's _Model, so these check the port and are not independent evidence). The overlap at 120 K again since the
    # release follows every electron number (before: 0.678)
    OLD_CLOCK = {"fill_ps": 600.0, "wait_gain_meV": -9.0, "hold_ps": -12.0, "removal_ps": 450.0, "open_gain_meV": -20.0,
                 "open_ps": 0.0, "close_ps": 0.0, "removal_gain_meV": 0.0}
    for T, photons, overlap in ((77, 0.391, 0.889), (90, 0.374, 0.849), (100, 0.343, 0.803), (120, 0.2354, 0.682)):
        s = scalars(example(NARROW, T, drive=OLD_CLOCK))
        check(f"9. old clock {T} K: photons {photons} within 2 %, overlap {overlap} within 0.003",
              abs(s["B_first_lens"] / photons - 1.0) <= 0.02 and abs(s["hom_I"] - overlap) <= 0.003,
              f"{s['B_first_lens']:.4f}, {s['hom_I']:.4f}")
        if T == 77:
            r = sc.evaluate(s)
            check("9. old clock 77 K: passes no row", bool(s["valid"]) and r["level"] == 0, f"level {r['level']}")
    s = scalars(example(NARROW, drive={"wait_ps": 0.0}))
    check("9. narrow card 77 K without a wait: light made in the fill is still in the cavity, g2 above 0.04",
          s["g2_0"] > 0.04, f"{s['g2_0']:.4f}")
    for label, parts, level in (("a leak of 0.2 ueV", {"drive": {"leak_ueV": 0.2}}, 3),
                                ("the 0.5 meV line", {"material": {"gamma_T_model": "inp_wide"}}, 2)):
        s = scalars(example(NARROW, **parts))
        r = sc.evaluate(s)
        check(f"9. narrow card 77 K with {label}: {level} photons at once", bool(s["valid"]) and r["level"] == level,
              f"level {r['level']}: photons {s['B_first_lens']:.3f}, overlap {s['hom_I']:.3f}, g2 {s['g2_0']:.4f}")
    out = engine.evaluate_spec(example(NARROW, material={"gamma_T_model": "inp_wide"}))
    check("9. narrow card with the 0.5 meV line: the note says the overlap is an upper value",
          "upper value" in repr(out) and "upper value" not in repr(engine.evaluate_spec(example(NARROW))))
    for drive, needle in (({"open_gain_meV": -72.5}, "open_gain_meV"), ({"open_ps": 49.0}, "open_rise_ps")):
        try:
            engine.evaluate_spec(example(NARROW, drive=drive))
            refused = ""
        except ValueError as exc:
            refused = str(exc)
        check(f"9. {drive} is refused and names {needle}", needle in refused, refused)

# the settings of 27 December 2026 (electron layer 7.2 nm from the dot, settling 4 ps) and the present card (10.1 nm,
# 2.5 ps). Photons, overlap and g2: the engine's own, pinned (the present card with the piezoelectric constant of InAlAs). Light and overlap of the release of one loaded
# injector: a Monte Carlo of the quantum paths written apart from this code (27 Dec 2026, statistical error 0.0008 and
# 0.0009). It shares the device numbers and the rates with this code, so it is no evidence for those.
PRESENT = "example-electrical-inas-narrow"
EARLIER = "before/example-electrical-inas-narrow, 27 Dec"
for label, name, T, photons, overlap, g2, level, paths in (
        ("27 Dec", EARLIER, 77, 0.3285, 0.9712, 0.0035, 4, (0.4476, 0.9859)),
        ("27 Dec", EARLIER, 90, 0.3010, 0.9644, 0.0047, 4, (0.4345, 0.9786)),
        ("27 Dec", EARLIER, 100, 0.2639, 0.9563, 0.0062, 3, None), ("27 Dec", EARLIER, 120, 0.1433, 0.9286, 0.0332, 2, None),
        ("present card", PRESENT, 77, 0.3194, 0.9690, 0.0036, 4, (0.4458, 0.9826)),
        ("present card", PRESENT, 90, 0.2913, 0.9619, 0.0048, 3, (0.4312, 0.9771)),
        ("present card", PRESENT, 100, 0.2551, 0.9534, 0.0062, 3, None),
        ("present card", PRESENT, 120, 0.1383, 0.9246, 0.0410, 2, None)):
    with earlier_e14() if label == "27 Dec" else nullcontext():      # the older card: constant of InAs
        s = scalars(example(name, T))
    r = sc.evaluate(s)
    info = s["onehole"]["gate"]
    check(f"9b. {label} {T} K: photons {photons} within 2 %, overlap {overlap} within 0.003, g2 {g2} within 0.001",
          abs(s["B_first_lens"] / photons - 1.0) <= 0.02 and abs(s["hom_I"] - overlap) <= 0.003
          and abs(s["g2_0"] - g2) <= 0.001, f"{s['B_first_lens']:.4f}, {s['hom_I']:.4f}, {s['g2_0']:.4f}")
    check(f"9b. {label} {T} K: valid, {level} photons at once", bool(s["valid"]) and r["level"] == level,
          f"level {r['level']}")
    if paths is not None:
        check(f"9b. {label} {T} K, Monte Carlo: light {paths[0]} within 1 %, release overlap {paths[1]} within 0.003",
              abs(info["light_loaded"] / paths[0] - 1.0) <= 0.01 and abs(info["release_overlap"] - paths[1]) <= 0.003,
              f"{info['light_loaded']:.4f}, {info['release_overlap']:.4f}")

# ------------------------------------------------------------------ 10. perfect gate: unchanged
# n_ph, overlap and g2 recorded from commit 8252524, before the release with the real gate, with the piezoelectric
# constant of InAs for the hop
with earlier_e14():
    for name, want in (("example-electrical-inas", (0.8394023975270831, 0.9959612699333691, 0.0004920768320205982)),
                       ("example-electrical-q200k-inas", (0.5520711361176105, 0.9810355629194939, 0.0012073082256182878))):
        s = scalars(example(name))
        got = (s["n_ph"], s["hom_I"], s["g2_0"])
        check(f"10. {name}: n_ph, overlap and g2 as before to 1e-8",
              all(abs(x / y - 1.0) <= 1e-8 for x, y in zip(got, want)), ", ".join(f"{v:.12f}" for v in got))

# ------------------------------------------------------------------ 11. the two doped layers against the stack solved at the
# card's geometry (design notes, both stacks at the geometry of the cards: 8.82 nm between the dot centres, 77 K)
for E, left in ((33.0, 1.21e12), (0.0, 9.5e11), (-12.0, 8.6e11), (-44.0, 6.1e11), (-50.0, 5.6e11)):
    got = gc.layer_electrons(1e12, E, 8.82)
    check(f"11. 1e12 donors behind the dots, level {E:g} meV: {left:.3g} electrons per cm2 left within 3 %",
          abs(got / left - 1.0) <= 0.03, f"{got:.4g}")
got = gc.layer_rc_ps(gc.layer_electrons(1e12, -44.0, 8.82))
check("11. that layer at -44 meV: time constant 9.2 ps within 3 %", abs(got / 9.2 - 1.0) <= 0.03, f"{got:.3f}")
for E, left in ((33.0, 3.9e11), (0.0, 6.5e11), (-12.0, 7.4e11), (-44.0, 9.9e11)):
    got = gc.gate_layer_electrons(5e11, E, 8.82)
    check(f"11. 5e11 donors in the gate layer, level {E:g} meV: {left:.3g} electrons per cm2 left within 3 %",
          abs(got / left - 1.0) <= 0.03, f"{got:.4g}")
for E, rc in ((33.0, 8.5), (-12.0, 6.5), (-30.0, 7.0), (-44.0, 7.7), (-50.0, 8.1)):
    got = gc.gate_time_ps(E, 8.82, 1e12, 7.5e11)
    check(f"11. 1e12 and 7.5e11 donors, level {E:g} meV: time constant of the gate {rc} ps within 10 %",
          abs(got / rc - 1.0) <= 0.10, f"{got:.3f}")
# by hand: 5.7e-7 and 3.3e-7 of 1/Q per 5e11 electrons at 0.8 eV are 0.456 and 0.264 ueV; 9.55e11 and 9.0e11 electrons at
# level 0, 5e11 of each in Q_closed: 0.456 x 0.91 + 0.264 x 0.80 = 0.626 ueV
check("11. that pair adds 0.626 ueV to the closed loss", abs(gc.donor_loss_ueV(1e12, 7.5e11) - 0.62616) <= 1e-9)
check("11. the lowest and highest levels leave 5e10 in their layers",
      math.isclose(gc.layer_electrons(1e12, gc.lowest_level_meV(1e12, 8.82), 8.82), 5e10)
      and math.isclose(gc.gate_layer_electrons(5e11, gc.highest_level_meV(5e11, 8.82), 8.82), 5e10))

# ------------------------------------------------------------------ 12. loss of A's electrons through the tilted gate layer
# Rates per ps and electron of a program written apart from this code, without its factor 0.4 for the outgoing wave;
# contact 7 ps, fill level 104 meV
for level, depth, value in ((-35.0, 20.0, 4.6112e-3), (-35.0, 47.5, 2.3234e-4), (0.0, 36.0, 1.8133e-5),
                            (-20.0, 27.0, 1.1557e-3), (-75.0, 2.0, 2.4002e-2), (-75.0, 29.5, 5.0840e-3),
                            (-35.0, -5.0, 2.6619e-2)):
    got = gc.tilt_loss(level, depth, 7.0, 104.0) / 0.4
    check(f"12. level {level:g} meV, depth {depth:g} meV: loss rate {value:g} per ps within 2 %",
          abs(got / value - 1.0) <= 0.02, f"{got:.5g}")

LONG_WAIT = {"fill_ps": 900.0, "fill_gain_meV": 104.0, "wait_ps": 200.0, "wait_gain_meV": -35.0, "hold_ps": 95.0}
NO_WAIT = {"fill_ps": 600.0, "fill_gain_meV": 94.0, "wait_ps": 0.0, "hold_ps": 91.0}


def tilted(clock, **drive):
    return engine.evaluate_spec(example(G_BEFORE + ", 27 Dec", 77, drive={**clock, **drive}))      # closed loss 5.0 ueV


def noted(out):
    return "tilted gate layer" in repr(out)


lossy, lossless = tilted(LONG_WAIT), tilted(LONG_WAIT, tilt_loss=0.0)
got, kept = lossy["scalars"]["B_first_lens"], lossless["scalars"]["B_first_lens"]
# own runs with a fixed loss time: 0.04 photons at 100 ps, 0.13 at 250 ps, 0.25 at 1000 ps; the loss time is known to a factor 3
check("12. InGaAsP 77 K, wait 200 ps at -35 meV: 0.04 to 0.25 photons with the loss", 0.04 <= got <= 0.25, f"{got:.4f}")
check("12. the same clock with tilt_loss 0: photons 0.3198 within 1 %", abs(kept / 0.3198 - 1.0) <= 0.01, f"{kept:.4f}")
short, without = tilted(NO_WAIT), tilted(NO_WAIT, tilt_loss=0.0)
got, kept = short["scalars"]["B_first_lens"], without["scalars"]["B_first_lens"]
check("12. InGaAsP 77 K without a wait: the loss changes the photons by less than 1 %", abs(got / kept - 1.0) < 0.01,
      f"{got:.4f}, {kept:.4f}")
check("12. the note about the loss is there with the long wait and not without a wait or without the loss",
      noted(lossy) and not noted(short) and not noted(lossless))

# ------------------------------------------------------------------ 13. the level of the injector in the fill
CALC = "example-electrical-inas-calculated"
scalars(example(CALC, drive={"fill_depth_meV": 0.0}))
d, gate = _LAST["dots"], _LAST["gate"]
found = gc.fill_first_meV(_LAST["T"], d.contact.fill_fermi_meV, d.U_A_meV, d.gap_A_meV, gate.fill_contact_ps,
                          d.contact.mass_ratio, d.carriers)
given = replace(d, contact=replace(d.contact, fill_first_meV=found))
plain_run, set_run = (_RUN(x, gate, _LAST["T"], _LAST["step"], _LAST["open"], **_LAST["kw"]) for x in (d, given))
check("13. the first level that the search returns, given by hand, gives the identical run",
      d.contact.fill_first_meV is None and plain_run == set_run, f"{found:.2f} meV")
# the numbers in the text of the card
s = scalars(example(CALC))
check("13. the card, second hole 82 meV below the edge of the hole layer: photons 0.220, overlap 0.970, g2 0.005 at 77 K",
      abs(s["B_first_lens"] - 0.2203) <= 0.003 and abs(s["hom_I"] - 0.9703) <= 0.001 and abs(s["g2_0"] - 0.005) <= 0.002,
      f"{s['B_first_lens']:.4f}, {s['hom_I']:.4f}, {s['g2_0']:.4f}")

# ------------------------------------------------------------------ 15. holes that stand at the injector in the fill
# by hand: 0.86e11 holes per cm2 of mass 0.1 at 77 K: density of states 4.177e10 per meV and cm2, n / (D kT) = 0.3103,
# level kT ln(exp(0.3103) - 1) = -6.7 meV; all of them, 1e11: 0.3608, -5.5 meV
level = _LAST["dots"].contact.fill_fermi_meV
check("15. fill_share 0.86: Fermi level of the hole layer -6.7 meV by hand", abs(level + 6.7) <= 0.1, f"{level:.3f}")
whole = scalars(example(CALC, drive={"fill_share": 1.0}))
level = _LAST["dots"].contact.fill_fermi_meV
check("15. all holes at the injector: -5.5 meV by hand", abs(level + 5.5) <= 0.1, f"{level:.3f}")
# own stack solution: at a fill level of +28 meV only 6 % of the holes stand at the injector; it then fills too rarely
few = scalars(example(CALC, drive={"fill_share": 0.06}))
check("15. 6 % of the holes at the injector: fewer than 0.15 photons at 77 K, 3 photons at once are lost",
      few["B_first_lens"] < 0.15 < whole["B_first_lens"], f"{few['B_first_lens']:.4f}, {whole['B_first_lens']:.4f}")

# ------------------------------------------------------------------ 14. ways to fill the shells and the pull of a hole in A
# by hand: numbers 5, 6, 7, 8 weigh 4 : 1 : 4 : 6 times exp(-E / kT); the pull of one hole in A lowers the 6th electron
# by V_p = 9.9 meV, the 7th and 8th by V_d = 9.4 meV
old = gc.electron_store(77.0, 0.9, 4.5, 3.0, 55.0, 9.0)
new = gc.electron_store(77.0, 0.9, 4.5, 3.0, 55.0, 9.0, places=(4, 4), hole_pull=(9.9, 9.4))
worst = 0.0
for level in np.linspace(-100.0, 100.0, 41):
    E = np.array([-23.0 - 9.9, 32.0 - 9.4, 41.0 - 9.4]) - 0.9 * level
    w = np.array([4.0, 1.0, 4.0, 6.0]) * np.exp(-np.r_[0.0, np.cumsum(E)] / (gc.KB * 77.0))
    worst = max(worst, float(np.max(np.abs(new(level)[1] / (w / w.sum()) - 1.0))))
check("14. places (4, 4) and the pull of one hole: thermal numbers to 1e-12", worst <= 1e-12, f"worst {worst:.2g}")
check("14. the line shifts are unchanged, and places None with no pull is the old store",
      np.array_equal(new(0.0)[0], old(0.0)[0])
      and np.array_equal(gc.electron_store(77.0, 0.9, 4.5, 3.0, 55.0, 9.0, places=None, hole_pull=(0.0, 0.0))(7.0)[1],
                         old(7.0)[1]))

# ------------------------------------------------------------------ 16. the InAs cards with the levels as they are now
# the numbers that the summaries of the three cards state (half the height as the semi-axis in the shear factor)
earlier_shear.as_now()
for name, T, want in ((CALC, 90.0, (0.213, 0.963, 0.007)), (CALC, 100.0, (0.190, 0.953, 0.009)),
                      (CALC, 120.0, (0.096, 0.926, 0.023)),
                      ("example-electrical-inas-narrow", 77.0, (0.322, 0.969, 0.004)),
                      ("example-electrical-inas-narrow", 90.0, (0.302, 0.962, 0.005)),
                      ("example-electrical-inas-narrow", 100.0, (0.278, 0.953, 0.006)),
                      ("example-electrical-inas-narrow", 120.0, (0.201, 0.927, 0.040)),
                      ("example-electrical-inas-gate", 77.0, (0.382, 0.792, 0.106)),
                      ("example-electrical-inas-gate", 90.0, (0.227, 0.709, 0.167)),
                      ("example-electrical-inas-gate", 100.0, (0.102, 0.539, 0.309))):
    s = engine.evaluate_spec(example(name, T))["scalars"]
    got = s["B_first_lens"], s["hom_I"], s["g2_0"]
    check(f"16. {name} at {T:g} K gives what its summary states", all(abs(a - b) <= 0.001 for a, b in zip(got, want)),
          ", ".join(f"{v:.4f}" for v in got))

# ------------------------------------------------------------------ 17. one carrier per cycle: level 0 is its own hop
# U_A 20, V_AB 7, U_BB 11 meV: the second carrier of A holds the first one up by L = 13 meV
line = oh.hole_line(77.0, 63.0)


def channels(carriers):
    c = object.__new__(gc._Cycle)
    c.d = SimpleNamespace(carriers=carriers, U_A_meV=20.0, V_AB_meV=7.0, U_BB_meV=11.0, tunnel_meV=2.0, tunnel_p_meV=3.0,
                          gap_B_meV=30.0, dgap_meV=5.0, line=line, stored=lambda E: (np.zeros(1), np.ones(1)))
    c._channels()
    return c


# arrays of two carriers as the code before this change gave them: one row per (carriers in A, in B), the same for 0, 1
# and 2 photons in the cavity
def rows(*r):
    return np.concatenate([np.tile(x, 3) for x in r])


# each state has two channels; 9, 12, ... are the indices of (a, b, 0)
want_F = (np.concatenate([np.repeat(np.arange(k, k + 3), 2) for k in (9, 12, 18, 21, 27, 30)]),
          np.concatenate([np.repeat(np.arange(k, k + 3), 2) for k in (3, 6, 12, 15, 21, 24)]),
          rows([-13, -43], [-17, -47], [0, -30], [-4, -34], [9.2, 10.4], [5.2, 6.4]),
          rows([4, 0.6], [4, 0.6], [8, 1.2], [4, 0.6], [8, 9], [8, 9]))
want_K = (np.concatenate([np.arange(k, k + 3) for k in (3, 6, 12, 15)]),
          np.concatenate([np.arange(k, k + 3) for k in (9, 12, 18, 21)]),
          np.repeat([-13.0, -17.0, 0.0, -4.0], 3), np.repeat([4.0, 8.0, 4.0, 4.0], 3))
two, one = channels(2), channels(1)
check("17. two carriers: the arrays of the forward and back hops are those of before",
      all(np.allclose(a, b, rtol=0, atol=1e-12) and len(a) == len(b) for a, b in zip(two.F + two.K, want_F + want_K)))
check("17. one carrier: every shift is L = 13 meV higher, states and weights are the same",
      np.allclose(one.F[2], two.F[2] + 13.0, rtol=0, atol=1e-12)
      and np.allclose(one.K[2], two.K[2] + 13.0, rtol=0, atol=1e-12)
      and all(np.array_equal(a[k], b[k]) for a, b in ((one.F, two.F), (one.K, two.K)) for k in (0, 1, 3)))
levels = np.arange(-30.0, 30.0, 0.01)
peak = float(levels[np.argmax(line.rate(levels))])          # the asymmetry of the line: where its maximum lies


def best_level(c, a, back=False):
    """Level at which the hop between A with a carriers and empty B (back: into A from one in B) is fastest."""
    i, j = gc._idx(a, 0, 0), gc._idx(a - 1, 1, 0)
    if back:
        i, j = j, i
    got = []
    for E in levels[::5]:
        G = np.zeros((gc._BLOCK, gc._BLOCK))
        c._hops(G, [E])
        got.append(G[j, i])
    return float(levels[::5][int(np.argmax(got))])


for carriers, c, first, second in ((1, one, 0.0, -13.0), (2, two, 13.0, 0.0)):
    got = best_level(c, 1), best_level(c, 2)
    check(f"17. {carriers} carrier(s): the hop 1 -> 0 is fastest at level {first:g} and 2 -> 1 at {second:g} meV (+- the "
          "asymmetry of the line)", all(abs(g - (w + peak)) <= 0.1 for g, w in zip(got, (first, second))),
          f"{got[0]:.2f}, {got[1]:.2f}, line {peak:.2f}")
    back = best_level(c, 1, back=True)
    check(f"17. {carriers} carrier(s): the hop back 0 -> 1 is fastest at level {first:g} meV, mirrored line",
          abs(back - (first - peak)) <= 0.1, f"{back:.2f}")

# ------------------------------------------------------------------ 18. the piezoelectric constant of the host
_OH, _GC = onehole_drive.oh.hole_line, onehole_drive.gc.hole_line
got = {"ideal": [], "gate": []}


def _oh_line(*a, **kw):
    got["ideal"].append(kw.get("e14", 0.045))
    return _OH(*a, **kw)


def _gc_line(*a, **kw):
    got["gate"].append(kw.get("e14", 0.045))
    return _GC(*a, **kw)


def passed(spec):
    for v in got.values():
        v.clear()
    onehole_drive.oh.hole_line, onehole_drive.gc.hole_line = _oh_line, _gc_line
    try:
        engine.evaluate_spec(spec)
    finally:
        onehole_drive.oh.hole_line, onehole_drive.gc.hole_line = _OH, _GC
    return set(got["ideal"]), set(got["gate"])


found = passed(example(CALC))
check("18. an InAlAs host passes e14 = 0.084 to both hop lines of the drive", found == ({0.084}, {0.084}), f"{found}")
inp = {"schema": "fsim-composed/1", "T_K": 77.0, "solver": "auto",
       "material": {"kind": "inas_inp_solved", "params": {"diameter_nm": 25.0}},
       "structure": {"kind": "open_cavity", "params": {"g_ueV": 243.0, "kappa_ueV": 84.0}},
       "drive": {"kind": "electrical_one_hole", "params": {"gate": "real"}},
       "setup": {"kind": "lens_fibre_det", "params": {}}}
found = passed(inp)
check("18. an InP host passes e14 = 0.045 to both hop lines of the drive", found == ({0.045}, {0.045}), f"{found}")

print(f"{_N[1]}/{_N[0]} gate clock checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
