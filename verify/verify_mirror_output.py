"""Checks of fsim_core/mirror_output.py (the output through an arm that ends in a mirror) and of its choice in the
one-hole drive, against numbers the module did not produce: hand formulas and two programs of the main session
(delay equations with random trajectories of the dot). Everything is calculated, nothing is measured.

Run from the repo root: python verify/verify_mirror_output.py
Prints one line per check and "N/N mirror_output checks passed"; exits 0 iff all pass.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402
import yaml                                                    # noqa: E402
from dataclasses import replace                                # noqa: E402

from fsim_core import mirror_output as mo                      # noqa: E402
from fsim_core.compose import engine                           # noqa: E402
from fsim_core.compose.solvers import SolverUnavailable        # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  (' + detail + ')') if detail else ''}", flush=True)


# the chosen arm, and the dot and clock of the random trajectories (opus_arm_check3.py of the main session)
CHOSEN = mo.MirrorArm(coupling_ueV=2.754, round_trip_ps=5.2, loss=0.1437, swing=0.668, chip_mirror=0.715,
                      chip_phase=-1.059, ramp_ps=37.6, feed_ps=10.0)
DOT = dict(hop_ps=33.0, g_ueV=96.6, linewidth_ueV=63.0, refill_ps=4.06, step_ps=190.0, loss_ueV=4.72)
TRAJ = mo.Source(start_ps=-40.1, **DOT)
# the 44 um arm of an earlier design (opus_arm_check2.py, which ran it with a feed of 1 ps)
LONG = mo.MirrorArm(coupling_ueV=15.8, round_trip_ps=6.4, loss=0.149, swing=1.0, ramp_ps=50.0, feed_ps=1.0)

# ------------------------------------------------------------------ 1. energy
worst = 0.0
for arm in (replace(CHOSEN, loss=0.0), replace(LONG, loss=0.0), replace(CHOSEN, loss=0.0, chip_mirror=0.9)):
    worst = max(worst, abs(mo.opened(arm).share - 1.0))
check("1. no loss anywhere: all the light of the open store reaches the chip", worst < 1e-6, f"off by {worst:.1e}")
dark = mo.Source(start_ps=-40.0, **{**DOT, "loss_ueV": 0.0})
got = mo.emission(replace(CHOSEN, loss=0.0), dark, end_ps=4000.0).photons
want = -math.expm1(-dark.step_ps / dark.hop_ps)          # every hole that has hopped gives its photon to the chip
check("1. no loss anywhere: with the dot, every hole that hopped gives a photon on the chip", abs(got - want) < 1e-6,
      f"{got:.8f} against {want:.8f}")

# ------------------------------------------------------------------ 2. by hand
# No partial mirror and tau -> 0. The wave that returns is r = z a with z = sqrt(1-A) exp(i phi), and c = 0, so
# a = k s, r = z k s and b = r + k s = k (1 + z) s with k^2 = G0 / 2. Then ds/dt = -k^2 s - k r = -k^2 (1 + z) s.
# Open, phi = 0, A = 0: z = 1, |s|^2 falls at 4 k^2 = 2 G0 (the two waves add up), so the width is 2 G0.
# Closed, phi = pi: z = -sqrt(1-A), the light to the chip is |b|^2 = G0/2 (1 - sqrt(1-A))^2 per unit |s|^2.
G0, A, DT = 2.0, 0.1437, 0.01
short = mo.MirrorArm(coupling_ueV=G0, round_trip_ps=2 * DT, loss=0.0, swing=1.0)
width = mo.opened(short, DT).width_ueV
check("2. by hand: no partial mirror, tau -> 0: the open width is 2 G0", abs(width / (2 * G0) - 1) < 0.01,
      f"{width:.5f} ueV against {2 * G0:g}")
leak = mo.closed(replace(short, loss=A), 0.0, DT).leak_ueV
want = G0 / 2 * (1 - math.sqrt(1 - A)) ** 2
check("2. by hand: no partial mirror, tau -> 0: the closed leak is G0/2 (1 - sqrt(1-A))^2", abs(leak / want - 1) < 0.01,
      f"{leak:.6f} ueV against {want:.6f}")

# ------------------------------------------------------------------ 3. steady leak of the chosen arm
phi = math.pi + np.linspace(-math.pi, math.pi, 200001)
z = math.sqrt(1 - CHOSEN.loss) * np.exp(1j * phi)
formula = float(np.min(np.abs(1 + z) ** 2 / np.abs(1 - z * CHOSEN.chip_mirror * np.exp(1j * CHOSEN.chip_phase)) ** 2
                       * (1 - CHOSEN.chip_mirror**2) * CHOSEN.coupling_ueV / 2))
shut = mo.closed(CHOSEN, 4.72)
check("3. steady leak of the chosen arm: the module and the closed formula lie in 0.0005 to 0.003 ueV",
      0.0005 <= shut.leak_ueV <= 0.003 and 0.0005 <= formula <= 0.003,
      f"module {shut.leak_ueV:.5f}, formula {formula:.5f} (without the share in the store)")

# ------------------------------------------------------------------ 4. random trajectories
t0 = time.time()
got = mo.emission(CHOSEN, TRAJ)
one = time.time() - t0
check("4. chosen arm against the random trajectories: photons 0.230 within 3 %", abs(got.photons / 0.230 - 1) <= 0.03,
      f"{got.photons:.4f} (trajectories 0.228 to 0.232)")
check("4. chosen arm against the random trajectories: overlap 0.97375 within 0.004",
      abs(got.overlap - 0.97375) <= 0.004, f"{got.overlap:.4f} (trajectories 0.973 to 0.9745)")
check("4. chosen arm against the random trajectories: early share 0.0125 within 0.003", abs(got.early - 0.0125) <= 0.003,
      f"{got.early:.4f}")

# ------------------------------------------------------------------ 5. the 44 um arm
got = mo.emission(LONG, mo.Source(start_ps=-30.0, **DOT))
check("5. 44 um arm: overlap 0.795 +- 0.02", abs(got.overlap - 0.795) <= 0.02, f"{got.overlap:.4f}")
check("5. 44 um arm: early share 0.13 +- 0.02", abs(got.early - 0.13) <= 0.02, f"{got.early:.4f}")

# ------------------------------------------------------------------ 6. run time towards 0
clock = mo.Source(start_ps=-40.0, **DOT)
near = replace(CHOSEN, round_trip_ps=0.1, chip_round_trip_ps=0.05, feed_ps=0.0)
got = mo.correction(near, clock, 0.05)
check("6. run time towards 0, ramp of 37.6 ps in both: both correction ratios within 0.01 of 1",
      abs(got.photon_ratio - 1) <= 0.01 and abs(got.overlap_ratio - 1) <= 0.01,
      f"photons {got.photon_ratio:.4f}, overlap {got.overlap_ratio:.4f}; the arm ramps its phase, so its width does not "
      "rise linearly as the plain one does")
got = mo.correction(replace(near, ramp_ps=0.0), clock, 0.05)
check("6. run time towards 0, instant switching (the two widths change alike): both ratios within 0.01 of 1",
      abs(got.photon_ratio - 1) <= 0.01 and abs(got.overlap_ratio - 1) <= 0.01,
      f"photons {got.photon_ratio:.4f}, overlap {got.overlap_ratio:.4f}")

# by hand, no partial mirror, tau -> 0, A = 0, swing 1: the width is G0 (1 + cos phi) = 2 G0 sin^2(pi x / 2) at the share x
# of the ramp. 10 % at x = 0.2048, 90 % at 0.7952, so the straight ramp takes 0.7380 T; the light is held back by T / 2 in
# all, so it starts at T / 2 - 0.3690 T = 0.1310 T.
delay, rise = mo.opening(replace(short, ramp_ps=40.0), DT)
check("6. by hand: no partial mirror, tau -> 0: straight ramp of 29.52 ps that starts 5.24 ps later, within 0.1 ps",
      abs(rise - 29.52) < 0.1 and abs(delay - 5.24) < 0.1, f"{rise:.2f} ps, {delay:.2f} ps later")

# ------------------------------------------------------------------ 7. time step
for name, arm, source in (("chosen arm", CHOSEN, TRAJ), ("44 um arm", LONG, mo.Source(start_ps=-30.0, **DOT))):
    a, b = mo.emission(arm, source, 0.25).overlap, mo.emission(arm, source, 0.125).overlap
    check(f"7. {name}: a halved time step moves the overlap by less than 0.002", abs(a - b) < 0.002,
          f"{a:.5f}, {b:.5f}")

# ------------------------------------------------------------------ 8. the drive
CARD = yaml.safe_load((ROOT / "cards" / "composed" / "example-electrical-inas-calculated.yaml")
                      .read_text(encoding="utf-8"))["design"]["composed"]
for name in ("output", "arm_coupling_ueV", "arm_round_trip_ps", "arm_loss", "arm_swing", "chip_mirror", "chip_phase",
             "arm_feed_ps"):                                   # the card uses the arm; the checks set it themselves
    CARD["drive"]["params"].pop(name, None)
CARD["drive"]["params"].update(hold_ps=-4.0, open_rise_ps=50.0, open_ps=60.0, close_ps=50.0)
ARM = dict(output="mirror arm", arm_coupling_ueV=2.754, arm_round_trip_ps=5.2, arm_loss=0.1437, arm_swing=0.668,
           chip_mirror=0.715, chip_phase=-1.059, arm_feed_ps=10.0, open_rise_ps=37.6, hold_ps=-40.0)
KEYS = ("arm_leak_ueV", "arm_added_loss_ueV", "arm_open_width_ueV", "arm_share_out", "arm_early_share",
        "arm_overlap_ratio", "arm_photon_ratio")


def spec(dp):
    sp = copy.deepcopy(CARD)
    sp["drive"]["params"].update(dp)
    return sp


def text(result):
    """The numbers of a result as text; the provenance lists the entered leaves and is left out."""
    scalars = {k: v for k, v in result["scalars"].items() if k != "provenance"}
    return json.dumps([scalars, result["curves"], result["series"]], sort_keys=True, default=repr)


plain = engine.evaluate_spec(spec({}))
named = engine.evaluate_spec(spec({"output": "width"}))
check("8. drive: output = width is the default, bit for bit, and has no arm diagnostics",
      text(plain) == text(named) and not any(k in plain["scalars"]["onehole"] for k in KEYS))
try:
    refused = engine.evaluate_spec(spec({**ARM, "gate": "ideal"}))["scalars"]
    why = "; ".join(refused.get("invalid_reasons", ()))
except SolverUnavailable as exc:
    why = str(exc)
check("8. drive: the mirror arm is refused without the real gate", "real gate" in why, why[:160])
t0 = time.time()
got = engine.evaluate_spec(spec(ARM))["scalars"]
info = got["onehole"]
check("8. drive: with the mirror arm all diagnostics are there", all(math.isfinite(info.get(k, math.nan)) for k in KEYS),
      ", ".join(f"{k[4:]} {info.get(k, math.nan):.4g}" for k in KEYS))
check("8. drive: the overlap ratio is below 1 and the note says that nobody has built it",
      info.get("arm_overlap_ratio", 2.0) < 1.0 and any("nobody has built" in n for n in got["notes"]),
      f"ratio {info.get('arm_overlap_ratio', math.nan):.4f}; whole run {time.time() - t0:.1f} s, one evaluation of the "
      f"light {one:.2f} s")

print(f"\n{sum(RESULTS)}/{len(RESULTS)} mirror_output checks passed")
sys.exit(0 if all(RESULTS) else 1)
