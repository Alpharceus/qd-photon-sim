"""Checks for the phc_waveguide direction factor f_dir (symmetric | mirror | chiral | both_ends).

Same semantics as hybrid_waveguide (fsim_core.hybrid_wg.f_dir); uppu2020 scalars are compared with values frozen on the
pre-change tree (2026-11-18, HEAD 4cf01ff).
Run: python verify/verify_phc_fdir.py   (exit code 0 iff all pass)
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsim_core import hybrid_wg as hwg                                    # noqa: E402
from fsim_core.compose import engine, papers                              # noqa: E402
from fsim_core.compose import registry as R                               # noqa: E402
from fsim_core.compose.types import EmitterModel                          # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


em = EmitterModel(E_X_meV=1850.0, lambda_nm=670.0, n_host=3.4, gamma0_ns=1.0, k_nr_ns=0.0, gamma_star_ns=0.1,
                  phonon=None, delta_xx_meV=3.0, gamma_xx_ratio=1.0, fss_ueV=0.0, transitions=frozenset({"X"}),
                  dipole="x", dEdT_meV_K=-0.3, sigma_sd_ueV=0.0, tau_sd_ns=1.0)


def phc(**kw):
    return R.get("structure", "phc_waveguide").response(kw, em, 4.2, 0.7)


base = {"n_g": 5.0, "A_eff_um2": 0.03, "eta_coupler": 0.7, "eta_prop": 0.95}
sym, both = phc(**base), phc(**base, f_dir_mode="both_ends")
mir1 = phc(**base, f_dir_mode="mirror", mirror_R=1.0)
chi1 = phc(**base, f_dir_mode="chiral", chiral_D=1.0)
eta0 = 0.7 * 0.95

check("registry default is symmetric", R.get("structure", "phc_waveguide").param("f_dir_mode").default == "symmetric")
check("symmetric: f_dir = 1/2, eta_out = 0.5 eta_coupler eta_prop (1e-15)",
      sym.extra["f_dir"] == 0.5 and abs(sym.eta_out - 0.5 * eta0) < 1e-15, f"{sym.eta_out:.6f}")
check("both_ends: f_dir = 1, eta_out = eta_coupler eta_prop; symmetric halves it (1e-15)",
      both.extra["f_dir"] == 1.0 and abs(both.eta_out - eta0) < 1e-15 and abs(sym.eta_out / both.eta_out - 0.5) < 1e-15)
check("mirror R = 1 (antinode): f_dir = 1, matches hybrid_wg.f_dir (1e-15); rate factor 1 + |r| = 2 on F_P",
      mir1.extra["f_dir"] == hwg.f_dir("mirror", 1.0, True, 0.0)[0] == 1.0 and abs(mir1.F_P / sym.F_P - 2.0) < 1e-12)
check("chiral D = 1: f_dir = 1 and eta_out = eta_coupler eta_prop",
      chi1.extra["f_dir"] == 1.0 and abs(chi1.eta_out - eta0) < 1e-15)
check("F_P unchanged by symmetric / both_ends / chiral (bit-identical)",
      sym.F_P == both.F_P == chi1.F_P == phc(**base, f_dir_mode="chiral", chiral_D=-0.3).F_P)
ok = True
for R_, ph in ((0.0, True), (0.5, True), (0.9, False), (1.0, False)):
    r = phc(**base, f_dir_mode="mirror", mirror_R=R_, mirror_phase_ok=ph)
    fd, rf = hwg.f_dir("mirror", R_, ph, 0.0)
    ok &= r.extra["f_dir"] == fd and abs(r.F_P / sym.F_P - rf) < 1e-12 and abs(r.eta_out - fd * eta0) < 1e-15
check("mirror: f_dir, rate factor and eta_out equal hybrid_wg.f_dir for R in {0, 0.5, 0.9, 1}, both phase settings", ok)
rb = phc(beta_direct=0.9, f_dir_mode="mirror", mirror_R=0.9)
check("entered beta_direct is not rescaled by the mirror rate factor: F_wg = beta/(1-beta) F_bg",
      abs(rb.F_P - 0.9 / 0.1 * 1.0) < 1e-12)
for bad, kw in (("f_dir_mode", {"f_dir_mode": "bogus"}), ("chiral_D", {"f_dir_mode": "chiral", "chiral_D": 1.5})):
    try:
        phc(**kw)
        check(f"invalid {bad} raises ValueError", False)
    except ValueError:
        check(f"invalid {bad} raises ValueError", True)

# uppu2020 frozen on the pre-change tree, 2026-11-18
FROZEN = {"B_lens": 0.7529913352927622, "hom_I": 0.9964080041135706, "g2_0": 0.004797885778785044}
s = engine.evaluate_spec(copy.deepcopy(papers.load_paper(ROOT / "cards" / "papers" / "uppu2020.yaml").device))["scalars"]
check("uppu2020 (f_dir_mode both_ends) scalars bit-identical to the pre-change values",
      all(float(s[k]) == v for k, v in FROZEN.items()), ", ".join(f"{k} {float(s[k])!r}" for k in FROZEN))

# example card: brightness halves (eta_out 0.665 -> 0.3325)
import yaml                                                                # noqa: E402
c = yaml.safe_load(open(ROOT / "cards" / "composed" / "example-waveguide-chip.yaml", encoding="utf-8"))["design"]["composed"]
sc = engine.evaluate_spec(copy.deepcopy(c))["scalars"]
check("example-waveguide-chip: symmetric, eta_out = 0.5 x 0.7 x 0.95 and B_lens = 0.2965872623979459 / 2 (pre-change value)",
      abs(float(sc["eta_out"]) - 0.3325) < 1e-12 and abs(float(sc["B_lens"]) - 0.2965872623979459 / 2) < 1e-12,
      f"B_lens {float(sc['B_lens']):.6f}")

n = sum(RESULTS)
print(f"{n}/{len(RESULTS)} phc_waveguide f_dir checks passed")
sys.exit(0 if n == len(RESULTS) else 1)
