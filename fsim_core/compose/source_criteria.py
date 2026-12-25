"""Is the photon source on screen good enough for the group's boson sampler?

The sampler is an 8-channel Clements mesh of Mach-Zehnder interferometers fed by ONE dot through a passive splitter
(800 MHz clock, chip transmission 0.597). Each level n is the number of photons used at once. Its limits were calculated
outside this repository [A: input from outside the repository], December 2026, and assume the 800 MHz clock; a slower
source changes the rate of runs, not the limits on overlap and g2. At the limit about 500 to 800 complete runs (median
over random meshes) separate the result from non-interfering photons by 5 standard deviations with detectors that give no
false counts. The 5-photon row does not hold with avalanche diodes, whose false counts spoil it.

This judges the SOURCE only: nothing here simulates the sampler, the chip or the detectors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    n: int            # photons at once
    photons: float    # photons per cycle at the source output, at least
    overlap: float    # indistinguishability (HOM overlap), at least
    g2: float         # g2(0), at most


LEVELS = (Level(2, 0.05, 0.90, 0.05), Level(3, 0.15, 0.94, 0.03),
          Level(4, 0.30, 0.96, 0.02), Level(5, 0.50, 0.96, 0.01))   # [A: input from outside the repository]
GOAL = 4
QUANTITIES = ("photons", "overlap", "g2")


def _finite(x):
    """x as a finite float, else None (None, NaN, infinity, not a number)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def check(photons, overlap, g2) -> dict:
    """{level, goal, passes_goal, rows, missing}. level = largest n whose limits, and those of every lower level, are met
    (else 0); missing = the quantities that keep the source from the next level. A value that is not finite fails."""
    values = {"photons": _finite(photons), "overlap": _finite(overlap), "g2": _finite(g2)}
    rows, level, missing, open_ = [], 0, [], True
    for lv in LEVELS:
        row = {"n": lv.n}
        for q in QUANTITIES:
            v, lim = values[q], getattr(lv, q)
            ok = v is not None and (v <= lim if q == "g2" else v >= lim)
            row[q] = {"value": v, "limit": lim, "ok": ok}
        row["ok"] = all(row[q]["ok"] for q in QUANTITIES)
        rows.append(row)
        if open_ and row["ok"]:
            level = lv.n
        elif open_:
            open_, missing = False, [q for q in QUANTITIES if not row[q]["ok"]]
    return {"level": level, "goal": GOAL, "passes_goal": level >= GOAL, "rows": rows, "missing": missing}


def evaluate(scalars: dict):
    """check() on an engine run's scalars (photons = B_first_lens, overlap = hom_I, g2 = g2_0), plus "gate"; None when
    the run has no photons per cycle (cw drives) or no overlap."""
    photons, overlap = _finite(scalars.get("B_first_lens")), _finite(scalars.get("hom_I"))
    if photons is None or overlap is None:
        return None
    out = check(photons, overlap, scalars.get("g2_0"))
    out["gate"] = _gate(scalars)
    return out


def _gate(scalars):
    """"ideal" or "real" for the two electrical drives (their solver's block in the scalars), None for any other."""
    for name in ("onehole", "oneway"):
        info = scalars.get(name)
        if isinstance(info, dict):
            return "real" if info.get("gate") else "ideal"
    return None
