"""Checks of the nitride turnstile loading mode (fsim_core/nitride_turnstile, drive.cycle_loading: turnstile).

Numbers the code did not produce:
* verify/data/nitride_turnstile_refs.json: made by the reviewer with separate code (20 rows: five designs at
  77/150/300 K with cap_p 2 and 300 K with cap_p 3), sharp bias edges;
* the Gaussian-density and GaN-disc Coulomb values and the 300 K charging-energy table of the turnstile physics
  brief (2026-12-22) section 1;
* the g2 values of the brief section 6a for the five designs at 300 K.
verify/data/nitride_turnstile_legacy_baseline.json holds the output of the ten pulse/SET cards captured before this
mode was added (old modes must stay bit-identical).

Run: python verify/verify_nitride_turnstile.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fsim_core import device, nitride_turnstile as nt, turnstile as ts  # noqa: E402
from fsim_core.compose import turnstile_drive  # noqa: E402
from fsim_core.turnstile_recipe import auto_recipe, default_rates  # noqa: E402

FAMILIES = ("cavity", "qw-fluctuation", "nonpolar", "nanowire-horizontal", "nanowire-vertical")
# brief section 6a, 300 K
G2_BRIEF = {"cavity": 1.0, "qw-fluctuation": 1.0, "nonpolar": 0.49, "nanowire-horizontal": 0.57,
            "nanowire-vertical": 0.59}
# brief section 1, 300 K: U_ee, U_hh, U_eh (meV)
U_BRIEF = {"cavity": (26.1, 29.9, 21.8), "qw-fluctuation": (14.3, 15.3, 12.4), "nonpolar": (28.0, 29.7, 28.8),
           "nanowire-horizontal": (22.8, 23.4, 23.0), "nanowire-vertical": (21.7, 23.0, 22.3)}
PASSED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    PASSED.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def raises(fn, text: str) -> bool:
    try:
        fn()
    except ValueError as exc:
        return text in str(exc)
    return False


def load(name: str):
    return device.DeviceDesign.load(os.path.join(ROOT, "cards", name + ".yaml"))


def data(name: str):
    with open(os.path.join(ROOT, "verify", "data", name), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------ reference rows

def check_refs() -> None:
    refs = data("nitride_turnstile_refs.json")
    refs = refs.get("rows", refs)
    rows = {k: v for k, v in refs.items() if isinstance(v, dict) and "g2f" in v}
    check("reference file holds 20 rows", len(rows) == 20, str(len(rows)))
    for key, r in rows.items():
        e = r["energies"]
        dot = ts.DotParams(U_ee=e["U_ee"], U_hh=e["U_hh"], U_eh=e["U_eh"], kappa=r["kappa"], D_e=e["D_e"],
                           D_h=e["D_h"], B_e=e["B_e"], B_h=e["B_h"], nu=r["nu"], Gamma_r=r["Gamma_r"],
                           k_rel=200.0, gamma_sf=0.01, d_bd=0.25, line_offsets=r["line_offsets"], name="nitride",
                           k_nr=r["k_nr"])
        rec = nt.recipe(dot, r["T_K"])
        out = ts.turnstile_cycle(dot, ts.Reservoirs(rec["Gamma_e"], rec["Gamma_h"], t_rc_ns=0.0), rec["phases"],
                                 r["T_K"], r["fwhm_meV"], filter_scale=r["filter_scale"], cap_p=r["cap_p"])
        got = (out["g2_filtered"], out["g2_all"], out["n_emitted"], sum(out["n_by_line"].values()))
        want = (r["g2f"], r["g2all"], r["NX"], r["N_all"])
        bad = []
        for name, a, b in zip(("g2f", "g2all", "NX", "N_all"), got, want):
            small_g2 = name.startswith("g2") and b < 0.05
            if not (abs(a - b) <= 0.002 if small_g2 else abs(a - b) <= 0.02 * abs(b)):
                bad.append(f"{name} {a:.6g} vs {b:.6g}")
        check(f"reference {key}", not bad, "; ".join(bad) or f"g2f {got[0]:.4g}, N_X {got[2]:.4g}")


# ------------------------------------------------------------------- Coulomb

def check_coulomb_gaussian() -> None:
    l, eps = 5.0, 10.0
    Q = nt.q_grid(5.0)
    r = np.linspace(0.0, 40.0, 4001)
    F = nt.form(r, np.exp(-r ** 2 / l ** 2) / (math.pi * l ** 2), Q)
    z = np.linspace(-9.0, 9.0, 361)

    def layer(z0):
        f = np.exp(-(z - z0) ** 2 / (2 * 0.02 ** 2))       # a delta layer
        return f / np.trapezoid(f, z)

    for z0, want in ((0.0, 36.09), (2.0, 26.95)):
        u = nt.coulomb_U(F, F, nt.G_kernel(z, layer(0.0), layer(z0), Q), Q, eps)
        check(f"Coulomb integral of Gaussians, offset {z0:g} nm: {want} meV", abs(u - want) <= 0.1, f"{u:.3f}")


def check_coulomb_disc() -> None:
    z = np.linspace(-9.0, 9.0, 361)
    f = np.where(np.abs(z) < 3.0, np.cos(math.pi * z / 6.0) ** 2, 0.0)
    f /= np.trapezoid(f, z)
    Q = nt.q_grid(25.0)
    F = nt.form(*nt.radial_density("hard", 25.0, j=2.404825557695773), Q)
    eps = nt.binary("GaN").eps_r
    u = nt.coulomb_U(F, F, nt.G_kernel(z, f, f, Q), Q, eps)
    check("GaN disc R 25 nm, 6 nm thick, eps_r 10.28: 13.5 meV", abs(eps - 10.28) < 0.005 and abs(u - 13.5) <= 0.1,
          f"{u:.3f}")


# ------------------------------------------------------------------- cards

def check_cards() -> dict:
    out = {}
    for fam in FAMILIES:
        d = load(f"nitride-{fam}-turnstile-design")
        old = load(f"nitride-{fam}-set-design")
        same = (d.nitride == old.nitride and d.thermal == old.thermal and d.drive.diode == old.drive.diode
                and d.drive.I_uA == old.drive.I_uA and d.filter == old.filter and d.dot == old.dot)
        check(f"{fam}: companion card has the SET card's design, turnstile loading, b_res 0, no island",
              same and d.drive.cycle_loading == "turnstile" and d.drive.b_res == 0.0 and d.drive.set_params == {}
              and old.drive.cycle_loading == "deterministic_pair" and old.drive.b_res == 0.1)
        t0 = time.time()
        sc = device.evaluate(d)["scalars"]
        k = sc["turnstile"]
        check(f"{fam}: 300 K row is valid and carries the turnstile block", sc["valid"] is True and k is not None,
              f"{time.time() - t0:.1f} s; {sc['invalid_reasons']}")
        if k is None:
            continue
        g2 = G2_BRIEF[fam]
        check(f"{fam}: g2_op within 5 % of {g2}", abs(sc["g2_op"] - g2) <= 0.05 * g2, f"{sc['g2_op']:.4f}")
        e = k["energies"]
        u = (e["U_ee_meV"], e["U_hh_meV"], e["U_eh_meV"])
        check(f"{fam}: U_ee, U_hh, U_eh match the brief table to 0.1 meV",
              all(abs(a - b) <= 0.1 for a, b in zip(u, U_BRIEF[fam])), ", ".join(f"{a:.2f}" for a in u))
        check(f"{fam}: not a device pass, a lower bound, U_min screen failing",
              sc["device_pass"] is False and k["lower_bound"] is True and k["lower_bound_reasons"]
              and k["screen"]["charging"]["pass"] is False and k["screen"]["control"]["pass"] is False)
        rep = 1e9 / k["period_ns"]
        notes = " | ".join(k["notes"])
        check(f"{fam}: period is the recipe sum, fluxes use 1/period, no background, notes say so",
              math.isclose(k["period_ns"], sum(k["recipe"]["times_ns"]), rel_tol=1e-12)
              and math.isclose(sc["rep_rate_hz"], rep, rel_tol=1e-12) and sc["background_flux_s"] == 0.0
              and math.isclose(sc["total_detected_flux_s"], sc["collected_flux_pulsed_s"], rel_tol=1e-12)
              and math.isclose(sc["rho_pulsed"], 1.0, rel_tol=1e-12) and nt.NOTE_BACKGROUND in notes
              and nt.NOTE_B_RES in notes and nt.NOTE_TERMINALS in notes)
        det = k["N_detected"]
        if d.platform == "ingan_gan_planar":
            flux_ok = math.isclose(sc["collected_flux_pulsed_s"], sc["eta_out"] * det * rep, rel_tol=1e-9)
        else:           # one geometric and one spectral factor: collected <= min of the two times all emitted
            flux_ok = 0.0 < sc["collected_flux_pulsed_s"] <= det * rep * (1 + 1e-9)
        check(f"{fam}: collected flux applies the collection factors once", flux_ok,
              f"{sc['collected_flux_pulsed_s']:.4g} /s, N_detected {det:.4g}")
        check(f"{fam}: p-shell cap 3 where D_h < kT", k["cap_p"] == 3 and e["D_h_meV"] < k["kT_meV"])
        out[fam] = (d, sc)
    return out


# ------------------------------------------------------------------ wiring

def check_rejections() -> None:
    def run(card, **kw):
        d = load(card)
        for key, v in kw.items():
            setattr(d.drive, key, v)
        return lambda: device.evaluate(d)

    for card in ("nitride-cavity-turnstile-design", "nitride-nanowire-vertical-turnstile-design"):
        plat = "planar" if "cavity" in card else "nanowire"
        check(f"{plat}: unknown drive.turnstile key rejected", raises(run(card, turnstile={"x": 1}), "unknown"))
        check(f"{plat}: terminals 2 rejected as not supported",
              raises(run(card, turnstile={"terminals": 2}),
                     "not supported: seed-and-hold needs independent electron and hole control"))
        check(f"{plat}: drive.turnstile with another cycle_loading rejected",
              raises(run(card, cycle_loading="rectangular", turnstile={"terminals": 3}), "requires"))
        check(f"{plat}: unknown cycle_loading still rejected", raises(run(card, cycle_loading="x"), "cycle_loading"))
    legacy = device.DeviceDesign()
    legacy.drive.cycle_loading = "turnstile"
    check("legacy platform rejects cycle_loading turnstile", raises(lambda: device.evaluate(legacy), "nitride-only"))
    c = nt.parse_config({})
    check("terminals absent: 3 used, marked undeclared, 0.1 ns edge",
          c == {"terminals": 3, "declared": False, "lever_arm": None, "t_rc_ns": 0.1})
    check("declared third terminal passes the control requirement", nt.parse_config({"terminals": 3})["declared"])


def check_poisson() -> None:
    deep = ts.GAN_ALN
    got = nt.matched_poisson(deep, 300.0, 35.0, 10.0, 1.0, 0.3)
    check("matched Poisson reference: same X photons per cycle on the rising branch",
          got["matched"] and math.isclose(got["n_emitted_X"], 0.3, rel_tol=1e-4) and got["mu"] > 0
          and ts.poisson_reference(deep, 300.0, 35.0, 0.9 * got["mu"], 10.0)["n_emitted"] < 0.3,
          f"mu {got['mu']:.4g}, g2 {got['g2_filtered']:.4g}")
    far = nt.matched_poisson(deep, 300.0, 35.0, 10.0, 1.0, 5.0)
    check("unreachable target is returned as not matched, with the brightest value",
          far["matched"] is False and "not reached" in far["note"] and 0.0 < far["n_emitted_X"] < 5.0,
          f"brightest {far['n_emitted_X']:.4g}")


def check_recipe() -> None:
    dot, kT = ts.GAN_ALN, ts.KB_MEV_K * 300.0
    Ge, Gh = default_rates(1.0, False)
    x_seed, x_hold, y_hold, times = auto_recipe(dot, kT, False, Ge, Gh)
    check("shared recipe (hot branch): -kT ln2, -(U_eh + 8 kT), -(U_eh/2), times 6/Gh, 4/Ge, 7/Gr",
          math.isclose(x_seed, -kT * math.log(2)) and math.isclose(x_hold, -(dot.U_eh + 8 * kT))
          and math.isclose(y_hold, -dot.U_eh / 2.0) and times == (3.0, 20.0, 7.0))
    check("compose turnstile drive uses the shared recipe function", turnstile_drive.auto_recipe is auto_recipe)


# ------------------------------------------------------------------ legacy

def _diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{path}: keys {sorted(set(a) ^ set(b))}")
        for k in set(a) & set(b):
            _diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):          # numpy versions differ in the last bits
        if not (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def check_legacy() -> None:
    base = data("nitride_turnstile_legacy_baseline.json")
    check("baseline holds the ten pulse/SET cards", len(base) == 10, str(len(base)))
    for name, want in base.items():
        r = device.evaluate(load(name))
        got = {"scalars": r["scalars"], "curves": {k: v.tolist() for k, v in r["curves"].items()}}
        got = json.loads(json.dumps(got, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        bad = _diff(got, want)
        check(f"{name}: output matches the pre-change baseline to 1e-9", not bad, "; ".join(bad[:3]))


def main() -> int:
    t0 = time.time()
    check_refs()
    check_coulomb_gaussian()
    check_coulomb_disc()
    check_recipe()
    check_poisson()
    check_rejections()
    check_cards()
    check_legacy()
    elapsed = time.time() - t0
    check("runtime under 90 s", elapsed < 90.0, f"{elapsed:.1f} s")
    print(f"{sum(PASSED)}/{len(PASSED)} nitride turnstile checks passed")
    return 0 if all(PASSED) else 1


if __name__ == "__main__":
    sys.exit(main())
