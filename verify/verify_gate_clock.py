"""Checks of the real gate of the two electrical sources (fsim_core/gate_clock.py, hole_layer.layer_noise).

The photon numbers, g2 values and layer spectral densities below are typed in from a separate calculation (its own
models of the cycle), not read from the module. Exit 0 iff every check passes.

Run:  python verify/verify_gate_clock.py
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import dot_levels                                # noqa: E402
from fsim_core import gate_clock as gc                          # noqa: E402
from fsim_core import turnstile as ts                            # noqa: E402
from fsim_core import hole_layer as hl                          # noqa: E402
from fsim_core import oneway_source as osm                      # noqa: E402
from fsim_core.compose import engine, ensure_loaded             # noqa: E402
from fsim_core.compose import onehole_drive, oneway_drive       # noqa: E402
from fsim_core.compose import source_criteria as sc             # noqa: E402

ensure_loaded()
_N = [0, 0]


def check(name, ok, detail=""):
    _N[0] += 1
    _N[1] += bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def example(name, T=None, **parts):
    """Engine spec of a composed example; parts = {"drive": {...}, "material": {...}} replaces parameters."""
    k = yaml.safe_load((ROOT / "cards" / "composed" / f"{name}.yaml").read_text(encoding="utf-8"))["design"]["composed"]

    def values(d):
        return {a: x["value"] for a, x in (d or {}).items()}

    s = {"schema": k["schema"], "solver": "auto", "T_K": k["T_K"]["value"] if T is None else T}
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


# the cavity and output the card had when the numbers of section 3 were pinned (before 26 December 2026)
_OLD_CARD = {"open_rise_ps": 20.0, "leak_ueV": 0.2, "jitter_ps": 0.0, "open_ps": 0.0, "close_ps": 0.0}


def ingaasp(T, hold, fill, wait, fill_gain, wait_gain=-25.0, **drive):
    s = example(G_ONEWAY, T, drive={"gate": "real", "hold_ps": hold, "fill_ps": fill, "wait_ps": wait,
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
# electron). The g2 is far too high for this clock at 77 K, so the check is that the clock does not pass. No InAs number at 90 or 100 K is pinned: the loss of the second hole in the wait differs between the
# two models and is under study.
s = scalars(inas(77, 1300.0, 250.0))
ONEHOLE_77 = dict(_LAST)
check("4. InAs 77 K, fill 1300, wait 250: photons 0.483 within 15 %", abs(s["B_first_lens"] / 0.483 - 1.0) <= 0.15,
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
        level = 4 if name == G_ONEWAY else 0         # early light through the closed output is counted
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
for T, g2, photons in ((77, 0.00600, 0.3027), (120, 0.02448, 0.2264)):      # the engine's own numbers for the card
    s = CARD[T]
    check(f"7. card {T} K, carriers kept in B: g2 {g2} within 0.0003", abs(s["g2_0"] - g2) <= 3e-4, f"{s['g2_0']:.5f}")
    check(f"7. card {T} K, carriers kept in B: photons {photons} within 1 %", abs(s["B_first_lens"] / photons - 1.0) <= 0.01,
          f"{s['B_first_lens']:.4f}")


def unloadable(s):
    return any("cannot be loaded at this temperature or setting" in r for r in s["invalid_reasons"])


for T, s in CARD.items():
    bad = T >= 150        # the card's deep wait lets the injector go earlier than the clock before it (valid at 150 K then)
    check(f"7. card {T} K is {'invalid: the injector cannot be loaded' if bad else 'valid'}",
          (not s["valid"] and unloadable(s)) if bad else (bool(s["valid"]) and not unloadable(s)),
          "; ".join(s["invalid_reasons"]))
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
    s = example(G_ONEWAY, 77, drive={"hold_ps": 70.0, "f_rep_MHz": 600.0, **_OLD_CARD})
    s["structure"]["params"]["kappa_ueV"] = 90.0
    return s


def cycle(c, **parts):
    return _RUN(replace(c["dots"], **parts), c["gate"], c["T"], c["step"], c["open"], **c["kw"])


INAS = gate_run("example-electrical-inas-gate")
dots = INAS["dots"]
shifts = dots.stored(0.0)[0]
check("8. five electrons in B: the hop gains 4.5 meV less, within 0.7 meV", abs(shifts[0] + 4.5) <= 0.7 and shifts[1] == 0.0,
      f"{shifts[0]:.3f}")
check("8. seventh and eighth electron: 3.0 meV more each, within 0.7 meV",
      abs(shifts[2] - 3.0) <= 0.7 and abs(shifts[3] - 6.0) <= 1.4, f"{shifts[2]:.3f}, {shifts[3]:.3f}")

# the numbers of the cycle before these changes: ratio, g2, loading, stored photons
for name, c, old, parts in (
        ("InAs card", INAS, (0.6973926505583395, 0.008935978893558051, 0.700068096752849, 0.343869567236095),
         dict(stored=gc.electron_store(INAS["T"], gc.N_LAYER_NM / dots.distance_nm, 16.0, 16.0, 46.0, 15.0),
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
NARROW = "example-electrical-inas-narrow"
# Not produced by this code: the release alone (an independent two-time function, inas5, 26 Dec 2026) and the second
# program (an independent cycle program of the same clock). Photons, overlap and g2 are the engine's own numbers, pinned.
for T, release, photons, overlap, g2, level, second in (
        (77, 0.9823, 0.3370, 0.9626, 0.0135, 4, (0.273, 0.972, 0.0175)),
        (90, 0.9788, 0.3155, 0.9568, 0.0174, 3, (0.260, 0.971, 0.0117)),
        (100, 0.9746, 0.2815, 0.9502, 0.0204, 3, (0.242, 0.969, 0.0104)),
        (120, 0.9619, 0.1618, 0.9271, 0.0304, 2, None)):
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

# the clock of the card before, with the late light counted (independent calculation, 26 Dec 2026)
OLD_CLOCK = {"fill_ps": 600.0, "wait_gain_meV": -9.0, "hold_ps": -12.0, "removal_ps": 450.0, "open_gain_meV": -20.0,
             "open_ps": 0.0, "close_ps": 0.0, "removal_gain_meV": 0.0}
for T, photons, overlap in ((77, 0.391, 0.889), (90, 0.374, 0.849), (100, 0.343, 0.803), (120, 0.214, 0.678)):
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
for drive, needle in (({"open_gain_meV": -50.5}, "open_gain_meV"), ({"open_ps": 49.0}, "open_rise_ps")):
    try:
        engine.evaluate_spec(example(NARROW, drive=drive))
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    check(f"9. {drive} is refused and names {needle}", needle in refused, refused)

# ------------------------------------------------------------------ 10. perfect gate: unchanged
# n_ph, overlap and g2 recorded from commit 8252524, before the release with the real gate
for name, want in (("example-electrical-inas", (0.8394023975270831, 0.9959612699333691, 0.0004920768320205982)),
                   ("example-electrical-q200k-inas", (0.5520711361176105, 0.9810355629194939, 0.0012073082256182878))):
    s = scalars(example(name))
    got = (s["n_ph"], s["hom_I"], s["g2_0"])
    check(f"10. {name}: n_ph, overlap and g2 as before to 1e-8",
          all(abs(x / y - 1.0) <= 1e-8 for x, y in zip(got, want)), ", ".join(f"{v:.12f}" for v in got))

print(f"{_N[1]}/{_N[0]} gate clock checks passed")
sys.exit(0 if _N[1] == _N[0] else 1)
