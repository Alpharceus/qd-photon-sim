"""Material registry of the composable engine (design 2.2, P2).

Each material system is a `Material` entry registered on import. All numbers
live in `data/materials.yaml` as provenance-tagged leaves (unit, tag in
V/DR/E/A, source); this module turns them into ParamSpecs and a
`build(vals, T_K) -> EmitterModel`.

Content source: .workers/devlib/p1-physics-brief.md section 4. Repo numbers
(InP phonon constants, anchored linewidth model, DOT_PRESETS binding-energy
band, E_LO) are imported at load time, not copied.

Conventions: rates 1/ns, energies meV, hbar = 6.582e-4 meV ns; gamma* is the
repo convention (coherence decays at (Gamma + gamma*)/2, so a measured excess
Lorentzian FWHM of W gives gamma* = W / hbar). The gamma*(T) model is linear by
default (lo_phonon for ingaasp_inp and the two solved InAs dots; the InP-family dots also offer inp_wide, see
_INP_WIDE), gamma*(4 K) + a_ac (T - 4 K), clipped at 0, with no LO-phonon term. devlib-p10e adds the switch
`gamma_T_model = "lo_phonon"`: the TOTAL non-resonant width of spectral.gamma_of_T,
Gamma(T) = Gamma0 + a_ac T + b_LO / (exp(E_LO/kT) - 1) with Gamma0 = gamma*(4 K) read as the T -> 0 width, a_ac the
slope and (b_LO_meV, E_LO_meV) the LO constants of the entry; gamma* = Gamma(T)/hbar (width_kind = "total": right for
spectral overlap and cw g2, wrong for resonant HOM, physics brief trap 3). b_LO_meV = 0 makes the two models agree up
to the 4 K reference. Tamariz et al., 2020 (GaN/AlN single dot, 76.8 meV at 300 K) is the transcription check.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import ClassVar

import yaml

from .. import cavity as _cavity
from .. import disk_levels as _disk_levels
from .. import dot_levels as _dot_levels
from .. import linewidth as _linewidth
from .. import materials as _materials
from .. import nitride_materials as _nitride
from .. import presets as _presets
from .. import qd_gf
from .. import turnstile as _turnstile
from ..spectral import gamma_of_T as _gamma_of_T
from .params import Leaf, ParamSpec, central
from .registry import REGISTRY, Material, register
from .types import EmitterModel, SolvedDot

HBAR_MEV_NS = 6.582119569e-4          # meV ns (repo value, lindblad.HBAR_MEV_NS)
HC_MEV_NM = 1239841.98                # meV nm
T_REF_K = 4.0
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "materials.yaml")
BAND_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "band_offsets.yaml")

_TAGS = ("V", "DR", "E", "A")
_CONVERT = {
    "ueV_to_rate": lambda x: x * 1.0e-3 / HBAR_MEV_NS,
    "meV_to_rate": lambda x: x / HBAR_MEV_NS,
}

_ADV = "advanced"
# display symbols (KaTeX TeX; Scully-Zubairy / Metcalf-van der Straten notation), keyed by the registry id
_TEX = {
    "lambda_nm": r"\lambda", "tau_bare_ns": r"\tau_{\mathrm{bare}}",
    "E_b_meV": r"E_{\mathrm b}", "gamma_xx_ratio": r"\Gamma_{XX}/\Gamma_{X}", "gamma_star_4K_ns": r"\Gamma_{\mathrm{ph}}(4\,\mathrm K)",
    "a_ac_ns_per_K": r"a_{\mathrm{ac}}", "alpha_ps2": r"\alpha", "D_c_eV": r"D_{\mathrm c}", "D_v_eV": r"D_{\mathrm v}",
    "rho_kg_m3": r"\rho", "c_LA_m_s": r"c_{\mathrm{LA}}", "l_xy_nm": r"\ell_{xy}", "l_z_nm": r"\ell_{z}",
    "n_host": r"n_{\mathrm{host}}", "E_LO_meV": r"E_{\mathrm{LO}}", "k_nr_ns": r"k_{\mathrm{nr}}",
    "sigma_sd_ueV": r"\sigma_{\mathrm{sd}}", "tau_sd_ns": r"\tau_{\mathrm{sd}}", "b_LO_meV": r"b_{\mathrm{LO}}",
    "fss_ueV": r"\delta_{\mathrm{FSS}}",
    "height_nm": r"h", "diameter_nm": r"d", "x_ga": r"x_{\mathrm{Ga}}", "T_design_K": r"T_{\mathrm{des}}",
    "dE_Xminus_meV": r"\Delta E_{X^-}",
}
# name -> (ParamSpec unit, group, help). Order = display order.
_PARAMS = {
    "lambda_nm": ("nm", "main", r"Zero-phonon exciton emission wavelength $\lambda$; $E_X = 1239841.98/\lambda$ meV with $\lambda$ in nm."),
    "tau_bare_ns": ("ns", "main", r"Bare (homogeneous-medium) exciton radiative lifetime $\tau_{\mathrm{bare}}$; $\Gamma_0 = 1/\tau_{\mathrm{bare}}$."),
    "E_b_meV": ("meV", "main", r"Biexciton binding energy $E_{\mathrm b}$, positive = binding ($E_{XX} = 2E_X - E_{\mathrm b}$)."),
    "gamma_xx_ratio": ("1", "main", r"Radiative rate ratio $\Gamma_{XX}/\Gamma_X$ of the biexciton to the exciton."),
    "gamma_star_4K_ns": ("1/ns", "main", r"Pure-dephasing linewidth $\Gamma_{\mathrm{ph}} = 2\gamma_{\mathrm{ph}} = 2/T_2^{*}$ at 4 K "
                                         r"(Scully-Zubairy $\gamma_{\mathrm{ph}}$ is the coherence decay rate; the exciton line has FWHM "
                                         r"$\hbar(\Gamma + k_{\mathrm{nr}} + \Gamma_{\mathrm{ph}})$ and $\Gamma_{\mathrm{ph}} = \mathrm{FWHM}_{\mathrm{excess}}/\hbar$). "
                                         r"Linear T model; LO term not included."),
    "a_ac_ns_per_K": ("1/ns/K", "main", r"Linear acoustic T-dephasing slope $a_{\mathrm{ac}}$: $\Gamma_{\mathrm{ph}}(T) = \Gamma_{\mathrm{ph}}(4\,\mathrm K) + a_{\mathrm{ac}}(T - 4\,\mathrm K)$, "
                                        r"clipped at $\geq 0$. LO term not included."),
    "alpha_ps2": ("ps^2", _ADV, r"Direct phonon coupling $\alpha$. 0 = compute from $D_{\mathrm c}, D_{\mathrm v}, \rho, c_{\mathrm{LA}}, \ell_{xy}, \ell_z$ "
                                r"(qd_gf.coupling_alpha_ps2); $> 0$ pins $\alpha$."),
    "D_c_eV": ("eV", _ADV, r"Conduction-band deformation potential (only $D_{\mathrm c} - D_{\mathrm v}$ enters $\alpha$)."),
    "D_v_eV": ("eV", _ADV, r"Valence-band deformation potential $D_{\mathrm v}$."),
    "rho_kg_m3": ("kg/m^3", _ADV, r"Matrix mass density $\rho$ (phonons are bulk LA of the matrix)."),
    "c_LA_m_s": ("m/s", _ADV, r"Matrix LA sound velocity $c_{\mathrm{LA}}$; cutoff $E_{\mathrm c} = \hbar\sqrt{2}\,c_{\mathrm{LA}}/\ell$ (qd_gf convention)."),
    "l_xy_nm": ("nm", _ADV, r"In-plane Gaussian confinement length $\ell_{xy}$ of the exciton wavefunction (not the island size)."),
    "l_z_nm": ("nm", _ADV, r"Growth-axis Gaussian confinement length $\ell_z$ of the exciton wavefunction."),
    "n_host": ("1", "main", r"Host refractive index $n_{\mathrm{host}}$ at the emission wavelength."),
    "E_LO_meV": ("meV", "main", r"LO phonon energy $E_{\mathrm{LO}}$ of the host (used by build() only when the temperature model is lo_phonon)."),
    "k_nr_ns": ("1/ns", "main", r"Photonless escape rate $k_{\mathrm{nr}}$ (carrier loss without photon emission); 0 unless stated [A]."),
    "sigma_sd_ueV": ("ueV", _ADV, r"Spectral-diffusion width $\sigma_{\mathrm{sd}}$ (Gaussian standard deviation)."),
    "tau_sd_ns": ("ns", _ADV, r"Spectral-diffusion correlation time $\tau_{\mathrm{sd}}$."),
}
# devlib-p10e: optional yaml leaf (entries that do not list it get the default: no LO coupling)
_OPTIONAL = {
    "b_LO_meV": {"value": 0.0, "tag": "A", "unit": "meV",
                 "source": "assumption: no LO-phonon linewidth coupling (gamma_T_model = lo_phonon then equals the "
                           "linear model up to the 4 K reference) [A]", "band": [0.0, 1.0e4]},
}
_OPTIONAL["fss_ueV"] = {"value": 0.0, "tag": "A", "unit": "ueV", "band": [0.0, 7000.0],
                        "source": "assumption: no fine-structure splitting modelled (0 = the two-level engine, bit-identical). Enter the "
                                  "paper value to switch on the V-system {G,X,Y} of a cross-polarised resonant_pulse [A]"}
_OPT_PARAMS = {"b_LO_meV": ("meV", "advanced", r"LO-phonon coupling $b_{\mathrm{LO}}$ of the total width $\Gamma(T) = \Gamma_0 + a_{\mathrm{ac}}T + "
                       r"b_{\mathrm{LO}}/(e^{E_{\mathrm{LO}}/k_{\mathrm B}T} - 1)$ (used only when the temperature model is lo_phonon).")}
# r4 (Fable pulsed 2.2): the fine-structure splitting is live again for cross_pol resonant_pulse drives
_OPT_PARAMS["fss_ueV"] = ("ueV", "advanced", r"Neutral-exciton fine-structure splitting $\delta_{\mathrm{FSS}}$ (X / Y dipole splitting). 0 = off. "
                          r"With a cross-polarised resonant_pulse drive it switches on the three-level V-system: the in-pulse photon is "
                          r"polarisation-gated by the quantum beat ($p_H = \tfrac12\delta^2/(\Gamma^2 + \delta^2)$ for a 45 deg excitation). "
                          r"Class ranges: InAs/GaAs 10-50 ueV, InGaAs 5-50 ueV [E].")
_ENUMS = (
    ParamSpec("gamma_T_model", "", "linear", tex=r"\Gamma_{\mathrm{ph}}(T)\ \mathrm{model}", choices=("linear", "lo_phonon"), tag="A", sweepable=False,
              source="user choice of the dephasing temperature model [A]",
              help=r"linear: $\Gamma_{\mathrm{ph}}(4\,\mathrm K) + a_{\mathrm{ac}}(T - 4\,\mathrm K)$ (default, bit-identical to before). lo_phonon: the total "
                   r"non-resonant width of spectral.gamma_of_T, $\Gamma_0 + a_{\mathrm{ac}}T + b_{\mathrm{LO}}/(e^{E_{\mathrm{LO}}/k_{\mathrm B}T} - 1)$, over $\hbar$ "
                   r"(non-resonant TOTAL width: fine for spectral overlap and cw $g^{(2)}$, wrong for resonant HOM)."),
    ParamSpec("charge_state", "", "X", tex=r"q_{\mathrm{X}}", choices=("X", "X+", "X-"), tag="A", sweepable=False,
              source="user choice of the emitting charge state [A]",
              help="Charge state of the emitter. X adds nothing; X+ and X- add the charged-exciton transition."),
    ParamSpec("dipole", "", "in_plane", tex=r"\hat{\boldsymbol\mu}", choices=("in_plane", "axial"), tag="A", sweepable=False,
              source="user choice of the transition dipole orientation [A]",
              help="Transition dipole orientation: in_plane (planar dot, bright in-plane) or axial (along growth axis, e.g. nanowire)."),
)

# eta_blink is a uniform setup-like factor (not a per-material literature number): it lives here, not in the yaml.
_BLINK = ParamSpec(
    "eta_blink", "1", 1.0, lo=0.5, hi=1.0, tag="A", group="main",
    source="assumed: no blinking / full on-fraction [A]",
    help=r"Blinking duty factor $\eta_{\mathrm{blink}}$ (on-fraction of the time the dot is bright). Multiplies $\eta_{\mathrm{rad}}$ and the collected "
         r"brightness (reported as $\eta_{\mathrm{rad}}^{\mathrm{eff}}$); it does NOT change the lifetime. Examples: Uppu et al., Sci. Adv. "
         r"6, eabc8268 (2020) $\eta_{\mathrm{rad}}$ 0.98 [V-from cards]; Wang et al., Phys. Rev. Lett. 122, 113602 (2019) 35 % "
         r"blinking loss [V-from cards] (on-fraction 0.65).", tex=r"\eta_{\mathrm{blink}}")

# extra parameters of a level-solved dot (yaml `dot:` section): name -> (ParamSpec unit, group, help)
_DOT_PARAMS = {
    "height_nm": ("nm", "main", r"Height $h$ of the InGaAsP dot (disk in InP)."),
    "diameter_nm": ("nm", "main", r"Base diameter $d$ of the InGaAsP dot."),
    "x_ga": ("1", "main", r"Gallium content $x_{\mathrm{Ga}}$ of Ga$_x$In$_{1-x}$As$_y$P$_{1-y}$ (InGaAsP, not InAs), 0 to 0.47; "
                          r"$y$ is solved for the target wavelength."),
    "T_design_K": ("K", "main", r"Design temperature $T_{\mathrm{des}}$: 0 = solve the composition at the run temperature; otherwise "
                                r"solve at $T_{\mathrm{des}}$ and let the wavelength shift at the run temperature (level solver)."),
    "dE_Xminus_meV": ("meV", "main", r"X$^-$ line relative to X, used by the turnstile. -0.6 meV [E] (Musial et al., "
                                     r"arXiv:2509.24500, InAsP/InP) or -4.7 meV [V] (Reimer et al., Appl. Phys. Lett. 94, "
                                     r"011108 (2009), InAs/InP)."),
}
# help text of the shared parameters that means something else for a level-solved dot
_DOT_HELP = {
    "lambda_nm": r"TARGET emission wavelength $\lambda$ of the InGaAsP/InP dot: the arsenic content is solved to reach it.",
    "l_xy_nm": r"In-plane Gaussian confinement length $\ell_{xy}$: 0 = from the level solver; $> 0$ pins it.",
    "l_z_nm": r"Growth-axis Gaussian confinement length $\ell_z$: 0 = from the level solver; $> 0$ pins it.",
}

# the same for the InAs dots whose height is solved (yaml `inas_host:`); they have no x_ga
_INAS_HELP = {
    "lambda_nm": r"TARGET emission wavelength $\lambda$; the dot height is solved to reach it when height_nm = 0.",
    "height_nm": r"Height $h$ of the InAs dot. 0 = solved for the target wavelength; $> 0$ = entered, and the wavelength "
                 r"follows from the level solver.",
    "diameter_nm": r"Base diameter $d$ of the InAs dot. Published 1550 nm dots are 24 to 65 nm wide (arXiv:2011.09198), on "
                   r"average 39 to 62 nm (arXiv:2509.02320).",
    "T_design_K": r"Design temperature $T_{\mathrm{des}}$: 0 = solve the height at the run temperature; otherwise "
                  r"solve at $T_{\mathrm{des}}$ and let the wavelength shift at the run temperature (level solver).",
    "l_xy_nm": _DOT_HELP["l_xy_nm"],
    "l_z_nm": _DOT_HELP["l_z_nm"],
}

# kinds whose levels can also be calculated (disk_levels): energy-dependent electron mass, four-band holes
_LEVEL_KINDS = ("ingaasp_inp", "inas_inalas_inp", "inas_inp_solved")
_LEVEL_ENUMS = (
    ParamSpec("level_model", "", "one-band", tex=r"\mathrm{levels}", choices=("one-band", "calculated"), tag="A",
              sweepable=False, source="user choice of the level model [A]",
              help="one-band: constant electron mass, one-band holes, disk tuned to look like a lens (default). "
                   "calculated: electron mass that grows with the energy, four-band holes and the strain of a flat disk; "
                   "line, shells, charging energies and the size solved for the wavelength all come from this "
                   "calculation."),
    ParamSpec("line_electrons", "", "auto", tex=r"N_{\mathrm{line}}", choices=("auto", "0", "2", "6"), tag="A",
              sweepable=False, source="user choice of the electrons present at the line [A]",
              help="Electrons the dot keeps when its line is calculated (calculated levels only). 0 = the neutral pair. "
                   "auto: 6 in InAlAs, 2 in InP."),
)

# EmitterModel field -> contributing parameter names (for EmitterModel.inputs)
_INPUT_FIELDS = {
    "E_X_meV": "lambda_nm", "lambda_nm": "lambda_nm", "n_host": "n_host", "gamma0_ns": "tau_bare_ns",
    "k_nr_ns": "k_nr_ns", "delta_xx_meV": "E_b_meV", "gamma_xx_ratio": "gamma_xx_ratio",
    "dipole": "dipole", "sigma_sd_ueV": "sigma_sd_ueV", "tau_sd_ns": "tau_sd_ns",
}


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def _repo_roots():
    return {"PhononParams": qd_gf.PhononParams(), "LinewidthParams": _linewidth.LinewidthParams(),
            "DOT_PRESETS": _presets.DOT_PRESETS, "E_LO_MEV": _linewidth.E_LO_MEV}


def _import_number(ref: str) -> float:
    root, *path = ref.split(".")
    cur = _repo_roots()[root]
    for key in path:
        cur = cur[key] if isinstance(cur, dict) else getattr(cur, key)
    return float(cur)


# dephasing_T model "inp_wide": zero-phonon width in meV at (T in K) of an InP-family dot [E]. Read from published whole
# lines (a charged InAs/InGaAlAs dash, Dusanowski et al., Appl. Phys. Lett. 108, 163108, 2016; a charged InAs/InP dot,
# Holewa et al., ACS Photonics, 2022) through this engine's own line shape; no coherence time is measured there [E]
_INP_WIDE = ((77.0, 0.5), (100.0, 1.2), (120.0, 2.2))
_INP_WIDE_KINDS = ("ingaasp_inp", "inas_inalas_inp")


def inp_wide_meV(T_K: float) -> float:
    """Log of the width linear in 1/T between the points of _INP_WIDE, the end slopes continued beyond them [E]."""
    x = 1.0 / max(float(T_K), 1e-6)
    i = 0 if x >= 1.0 / _INP_WIDE[1][0] else 1
    (t0, w0), (t1, w1) = _INP_WIDE[i], _INP_WIDE[i + 1]
    f = (x - 1.0 / t0) / (1.0 / t1 - 1.0 / t0)
    return math.exp(math.log(w0) + f * (math.log(w1) - math.log(w0)))


def width_note(material_kind: str, gamma_T_model, T_K: float):
    """The plain note of the electrical drives when the present width law is used at 60 K or above, else None."""
    if material_kind in _INP_WIDE_KINDS and gamma_T_model != "inp_wide" and T_K >= 60.0:
        return ("The line width at this temperature has not been measured for this kind of dot; the published whole "
                "lines suggest a wider one. Check gamma_T_model = inp_wide.")
    return None


def load_data(path: str = DATA_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_BAND_CACHE: dict = {}


def band_block(kind: str, path: str = BAND_PATH):
    """Display-only literature band offsets of a material kind (data/band_offsets.yaml), or None. No solver reads this;
    the Composer band panel draws from it. Returns a fresh copy of the yaml entry plus the file-level `note`."""
    import copy
    if path not in _BAND_CACHE:
        with open(path, "r", encoding="utf-8") as f:
            _BAND_CACHE[path] = yaml.safe_load(f)
    doc = _BAND_CACHE[path]
    ent = doc["materials"].get(kind)
    if ent is None:
        return None
    out = copy.deepcopy(ent)
    out["note"] = doc["note"]
    return out


def leaf_numbers(leaf: dict) -> tuple:
    """-> (kind, value-or-range) of a yaml leaf with imports resolved and
    `convert` applied. kind is 'value' or 'range'."""
    conv = _CONVERT[leaf["convert"]] if "convert" in leaf else (lambda x: x)
    if "value" in leaf:
        return "value", conv(leaf["value"])
    if "value_from" in leaf:
        return "value", conv(_import_number(leaf["value_from"]))
    if "range" in leaf:
        lo, hi = leaf["range"]
        return "range", (conv(lo), conv(hi))
    if "range_from" in leaf:
        lo, hi = (_import_number(r) for r in leaf["range_from"])
        return "range", (conv(lo), conv(hi))
    raise ValueError(f"leaf has no value/range: {leaf}")


def _spec_from_leaf(name: str, leaf: dict, help_override: str | None = None) -> ParamSpec:
    unit, group, base_help = {**_PARAMS, **_OPT_PARAMS, **_DOT_PARAMS}[name]
    base_help = help_override or base_help
    kind, num = leaf_numbers(leaf)
    scale = leaf.get("scale", "lin")
    help_ = base_help
    if kind == "range":
        lo, hi = num
        default = central(Leaf(path=name, kind="range", unit=unit, tag=leaf["tag"], range=(lo, hi), scale=scale))
        help_ += " Default = midpoint of the class range, not a prediction."
    else:
        default = num
        lo, hi = leaf.get("band", (None, None)) if "band" in leaf else (None, None)
    help_ += f" Source: {leaf['source']}"
    return ParamSpec(name, unit, float(default), lo=None if lo is None else float(lo),
                     hi=None if hi is None else float(hi), scale=scale, tag=leaf["tag"],
                     source=leaf["source"], help=help_, group=group, tex=_TEX[name])


# --------------------------------------------------------------------------
# the Material entry
# --------------------------------------------------------------------------
def _dEdT_meV_K(varshni: str, T_K: float) -> float:
    """Slope of the Varshni gap E(T) = E0 - a T^2/(T + b) at T [meV/K]. GaAs and
    InP from fsim_core.cavity.VARSHNI; GaN from fsim_core.nitride_materials."""
    if varshni == "GaN":
        g = _nitride.binary("GaN")
        a, b = g.alpha_eVK, g.beta_K
    else:
        a, b = _cavity.VARSHNI[varshni]
    return -1.0e3 * a * T_K * (T_K + 2.0 * b) / (T_K + b) ** 2


@dataclass(frozen=True)
class DataMaterial(Material):
    axis: ClassVar[str] = "material"
    varshni: str = "GaAs"

    def build(self, vals: dict, T_K: float) -> EmitterModel:
        vals = vals or {}

        def g(n):
            return vals.get(n, self.param(n).default)

        T = float(T_K)
        lam = float(g("lambda_nm"))
        if not lam > 0:
            raise ValueError(f"{self.kind}: lambda_nm must be > 0, got {lam}")
        tau = float(g("tau_bare_ns"))
        if not tau > 0:
            raise ValueError(f"{self.kind}: tau_bare_ns must be > 0, got {tau}")
        alpha = float(g("alpha_ps2"))
        ph = qd_gf.PhononParams(D_e_eV=float(g("D_c_eV")), D_h_eV=float(g("D_v_eV")),
                                rho_m_kg_m3=float(g("rho_kg_m3")), c_s_m_s=float(g("c_LA_m_s")),
                                l_xy_nm=float(g("l_xy_nm")), l_z_nm=float(g("l_z_nm")),
                                alpha_ps2=alpha if alpha > 0 else None)
        gs = max(0.0, float(g("gamma_star_4K_ns")) + float(g("a_ac_ns_per_K")) * (T - T_REF_K))
        model = str(g("gamma_T_model"))
        lo_model = model in ("lo_phonon", "inp_wide")        # inp_wide: never below the entry's lo_phonon law
        if lo_model:
            # total width of spectral.gamma_of_T in meV, back to a rate (Gamma0 = gamma*(4 K) as the T -> 0 width)
            G_meV = float(_gamma_of_T(max(T, 1e-6), float(g("gamma_star_4K_ns")) * HBAR_MEV_NS,
                                      float(g("a_ac_ns_per_K")) * HBAR_MEV_NS, float(g("b_LO_meV")),
                                      float(g("E_LO_meV"))))
            gs = max(0.0, G_meV / HBAR_MEV_NS)
        if model == "inp_wide":
            gs = max(gs, inp_wide_meV(T) / HBAR_MEV_NS)
        trans = {"X", "XX"}
        if g("charge_state") != "X":
            trans.add(str(g("charge_state")))
        inputs = {f: f"material.{p}" for f, p in _INPUT_FIELDS.items()}
        inputs["gamma_star_ns"] = ("material.gamma_star_4K_ns+a_ac_ns_per_K+b_LO_meV+E_LO_meV" if lo_model
                                   else "material.gamma_star_4K_ns+a_ac_ns_per_K")
        inputs["phonon"] = ("material.D_c_eV+D_v_eV+rho_kg_m3+c_LA_m_s+l_xy_nm+l_z_nm+alpha_ps2")
        # delta_xx_meV in the resonant_source.FockSource convention: NEGATIVE = bound (E_b > 0).
        return EmitterModel(
            E_X_meV=HC_MEV_NM / lam, lambda_nm=lam, n_host=float(g("n_host")),
            gamma0_ns=1.0 / tau, k_nr_ns=float(g("k_nr_ns")), gamma_star_ns=gs, phonon=ph,
            delta_xx_meV=-float(g("E_b_meV")), gamma_xx_ratio=float(g("gamma_xx_ratio")),
            fss_ueV=float(getattr(vals, "_d", vals).get("fss_ueV", self.param("fss_ueV").default)),   # untracked read: provenance only when attach() uses it
            transitions=frozenset(trans), dipole=str(g("dipole")),
            dEdT_meV_K=_dEdT_meV_K(self.varshni, T), sigma_sd_ueV=float(g("sigma_sd_ueV")),
            tau_sd_ns=float(g("tau_sd_ns")), inputs=inputs)


@dataclass(frozen=True)
class SolvedDotMaterial(DataMaterial):
    """InGaAsP (not InAs) dot in InP: the composition is solved for the target wavelength and the confinement lengths,
    transition energy and turnstile energies come from dot_levels (unmeasured dot)."""

    def build(self, vals: dict, T_K: float) -> EmitterModel:
        vals = vals or {}

        def g(n):
            return vals.get(n, self.param(n).default)

        em = super().build(vals, T_K)
        T = float(T_K)
        x, h, d = float(g("x_ga")), float(g("height_nm")), float(g("diameter_nm"))
        T_des, lam = float(g("T_design_K")), float(g("lambda_nm"))
        if not 0.0 <= x <= 0.47:
            raise ValueError(f"{self.kind}: x_ga must be in [0, 0.47], got {x}")
        for name, v in (("height_nm", h), ("diameter_nm", d)):
            if not v > 0.0:
                raise ValueError(f"{self.kind}: {name} must be > 0, got {v}")
        if not T_des >= 0.0:
            raise ValueError(f"{self.kind}: T_design_K must be >= 0, got {T_des}")
        if _calculated_levels(vals, g):
            return self._build_calculated(em, g, T, x, h, d, T_des, lam)
        y, lv = _dot_levels.ingaasp_design(x, h, d, T_des if T_des > 0.0 else T, lam)
        E_X = em.E_X_meV
        if T_des > 0.0 and T_des != T:
            lv = _dot_levels.ingaasp_levels(x, y, h, d, T)
            E_X = 1.0e3 * lv.E_X_eV
            lam = HC_MEV_NM / E_X
        l_xy, l_z = float(g("l_xy_nm")), float(g("l_z_nm"))
        phonon = replace(em.phonon, l_xy_nm=l_xy if l_xy > 0.0 else lv.l_xy_nm, l_z_nm=l_z if l_z > 0.0 else lv.l_z_nm)
        strain = _materials.mismatch(lv.system.dot, lv.system.substrate, T)
        energies, params, error = _turnstile_energies(lv, g, "InGaAsP/InP")
        solved = SolvedDot(y, strain, energies, params, error, height_nm=h, diameter_nm=d)
        dot_in = "+".join(("material.x_ga", "height_nm", "diameter_nm", "T_design_K", "lambda_nm"))
        inputs = {**em.inputs, "E_X_meV": dot_in, "lambda_nm": dot_in, "solved": dot_in + "+dE_Xminus_meV+E_b_meV",
                  "phonon": em.inputs["phonon"] + "+x_ga+height_nm+diameter_nm+T_design_K+lambda_nm"}
        return replace(em, E_X_meV=E_X, lambda_nm=lam, phonon=phonon, solved=solved, inputs=inputs)

    def _build_calculated(self, em, g, T, x, h, d, T_des, lam):
        stored = _line_electrons(g, "InP")
        T0 = T_des if T_des > 0.0 else T
        y = _disk_levels.design_arsenic("InP", x, h, d, T0, lam, stored)
        spec = ("InGaAsP", x, y)
        dk = _disk_levels.disk_dot("InP", spec, h, d, T, stored)
        strain = _materials.mismatch(_disk_levels.dot_material(spec, T), _materials.binary("InP"), T)
        text = (f"InGaAsP dot in InP (unmeasured; InGaAsP, not InAs): solved y_as = {y:.4f}, strain "
                f"{100.0 * strain:.2f} %, calculated levels, line with {dk.stored} stored electrons")
        dot_in = "+".join(("material.x_ga", "height_nm", "diameter_nm", "T_design_K", "lambda_nm", "level_model",
                           "line_electrons"))
        return _with_calculated(em, g, dk, spec, y, strain, "InGaAsP", "InP", text, dot_in,
                                "+x_ga+height_nm+diameter_nm+T_design_K+lambda_nm+level_model+line_electrons")


def _calculated_levels(vals, g) -> bool:
    """Whether the calculated level model is chosen. The default is looked at untracked, so that it leaves no mark in
    the provenance of a one-band run."""
    if str(getattr(vals, "_d", vals).get("level_model", "one-band")) != "calculated":
        return False
    return str(g("level_model")) == "calculated"


def _line_electrons(g, host: str) -> int:
    n = str(g("line_electrons"))
    return (6 if host == "InAlAs" else 2) if n == "auto" else int(n)


def _with_calculated(em, g, dk, spec, y_as, strain, dot, host, text, dot_in, phonon_in):
    """EmitterModel of a dot whose levels come from disk_levels (dk)."""
    energies, params, error = _calculated_energies(dk, g, f"{dot}/{host}")
    shells = {"D_e": dk.D_e_meV, "D_e2": dk.D_e2_meV, "D_h": dk.D_h_meV, "D_h2": dk.D_h2_meV}
    solved = SolvedDot(y_as, strain, energies, params, error, dot=dot, host=host, height_nm=dk.height_nm,
                       diameter_nm=dk.diameter_nm, shells=shells, text=text, calculated=dk, dot_spec=spec)
    l_xy, l_z = float(g("l_xy_nm")), float(g("l_z_nm"))
    phonon = replace(em.phonon, l_xy_nm=l_xy if l_xy > 0.0 else dk.l_xy_nm, l_z_nm=l_z if l_z > 0.0 else dk.l_z_nm)
    inputs = {**em.inputs, "E_X_meV": dot_in, "lambda_nm": dot_in, "solved": dot_in + "+dE_Xminus_meV+E_b_meV",
              "phonon": em.inputs["phonon"] + phonon_in}
    return replace(em, E_X_meV=dk.E_X_meV, lambda_nm=dk.line_nm, phonon=phonon, solved=solved, inputs=inputs)


def _calculated_energies(dk, g, name: str) -> tuple:
    """(energies, DotParams, error) like _turnstile_energies, with the charging energies of disk_levels."""
    missing = [c for c, gap in (("electron", dk.D_e_meV), ("hole", dk.D_h_meV)) if gap is None]
    if missing:
        return {}, None, (f"turnstile: no bound {' or '.join(missing)} p shell in this dot: the shell spacing is "
                          "undefined (enlarge the dot or enter the energies manually)")
    levels = SimpleNamespace(p_bound_e=True, p_bound_h=True, rms={"e_r": dk.r_e_nm, "h_r": dk.r_h_nm}, eps_r=12.5,
                             sp_split_e=dk.D_e_meV, sp_split_h=dk.D_h_meV, dE_e_barrier=dk.B_e_meV,
                             dE_h_barrier=dk.B_h_meV)
    params = _turnstile.dot_params_from_levels(levels, dE_Xminus_meV=float(g("dE_Xminus_meV")),
                                               E_b_meV=float(g("E_b_meV")), name=name)
    src = "DR: calculated levels of a flat disk, unmeasured dot"
    tags = {**params.tags, **{n: src for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}}
    params = replace(params, U_ee=dk.U_ee_meV, U_hh=dk.U_hh_meV, U_eh=dk.U_eh_meV, tags=tags)
    return {n: getattr(params, n) for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}, params, ""


def _turnstile_energies(lv, g, name: str) -> tuple:
    """(energies, DotParams, error) of a level-solved dot; without a bound p shell the first two are empty."""
    try:
        params = _turnstile.dot_params_from_levels(lv, dE_Xminus_meV=float(g("dE_Xminus_meV")),
                                                   E_b_meV=float(g("E_b_meV")), name=name)
    except ValueError as exc:                    # only the turnstile needs the shells: it raises this
        return {}, None, str(exc)
    return {n: getattr(params, n) for n in ("U_ee", "U_hh", "U_eh", "D_e", "D_h", "B_e", "B_h")}, params, ""


@dataclass(frozen=True)
class InAsDotMaterial(DataMaterial):
    """InAs dot in In0.52Al0.48As or InP (`inas_host`): the dot height is solved for the target wavelength (or entered)
    and the confinement lengths, transition energy and turnstile energies come from dot_levels (unmeasured dot)."""
    inas_host: str = "InP"

    def build(self, vals: dict, T_K: float) -> EmitterModel:
        vals = vals or {}

        def g(n):
            return vals.get(n, self.param(n).default)

        em = super().build(vals, T_K)
        T, host = float(T_K), self.inas_host
        h, d = float(g("height_nm")), float(g("diameter_nm"))
        T_des, lam = float(g("T_design_K")), float(g("lambda_nm"))
        if not h >= 0.0:
            raise ValueError(f"{self.kind}: height_nm must be >= 0, got {h}")
        if not d > 0.0:
            raise ValueError(f"{self.kind}: diameter_nm must be > 0, got {d}")
        if not T_des >= 0.0:
            raise ValueError(f"{self.kind}: T_design_K must be >= 0, got {T_des}")
        if _calculated_levels(vals, g):
            return self._build_calculated(em, g, T, host, h, d, T_des, lam)
        E_X = em.E_X_meV
        if h > 0.0:
            lv = _dot_levels.inas_levels(host, h, d, T)
            E_X, lam = 1.0e3 * lv.E_X_eV, lv.lambda_nm
            size = f"height {h:.2f} nm entered, base {d:g} nm, emission {lam:.0f} nm"
        else:
            h, lv = _dot_levels.inas_design(host, d, T_des if T_des > 0.0 else T, lam)
            size = f"height {h:.2f} nm solved for {lam:.0f} nm, base {d:g} nm"
            if T_des > 0.0 and T_des != T:
                lv = _dot_levels.inas_levels(host, h, d, T)
                E_X = 1.0e3 * lv.E_X_eV
                lam = HC_MEV_NM / E_X
                size += f" at {T_des:g} K (emission {lam:.0f} nm at {T:g} K)"
        l_xy, l_z = float(g("l_xy_nm")), float(g("l_z_nm"))
        phonon = replace(em.phonon, l_xy_nm=l_xy if l_xy > 0.0 else lv.l_xy_nm, l_z_nm=l_z if l_z > 0.0 else lv.l_z_nm)
        strain = _materials.mismatch(lv.system.dot, lv.system.substrate, T)
        energies, params, error = _turnstile_energies(lv, g, f"InAs/{host}")
        where = "In0.52Al0.48As on InP" if host == "InAlAs" else "InP"
        text = (f"InAs dot in {where} (calculated levels; no dot of this design has been measured): {size}, strain "
                f"{100.0 * strain:.2f} %")
        solved = SolvedDot(1.0, strain, energies, params, error, dot="InAs", host=host, height_nm=h, diameter_nm=d,
                           shells=_dot_levels.shell_gaps(lv), text=text)
        dot_in = "+".join(("material.height_nm", "diameter_nm", "T_design_K", "lambda_nm"))
        inputs = {**em.inputs, "E_X_meV": dot_in, "lambda_nm": dot_in, "solved": dot_in + "+dE_Xminus_meV+E_b_meV",
                  "phonon": em.inputs["phonon"] + "+height_nm+diameter_nm+T_design_K+lambda_nm"}
        return replace(em, E_X_meV=E_X, lambda_nm=lam, phonon=phonon, solved=solved, inputs=inputs)


    def _build_calculated(self, em, g, T, host, h, d, T_des, lam):
        stored = _line_electrons(g, host)
        T0 = T_des if T_des > 0.0 else T
        entered = h > 0.0
        if not entered:
            h = _disk_levels.design_height(host, "InAs", d, T0, lam, stored)
        dk = _disk_levels.disk_dot(host, "InAs", h, d, T, stored)
        size = (f"height {h:.2f} nm entered, base {d:g} nm, emission {dk.line_nm:.0f} nm" if entered else
                f"height {h:.2f} nm solved for {lam:.0f} nm, base {d:g} nm")
        if not entered and T0 != T:
            size += f" at {T0:g} K (emission {dk.line_nm:.0f} nm at {T:g} K)"
        strain = _materials.mismatch(_materials.binary("InAs"), _materials.binary("InP"), T)
        where = "In0.52Al0.48As on InP" if host == "InAlAs" else "InP"
        text = (f"InAs dot in {where} (calculated levels: energy-dependent mass, four-band holes; no dot of this design "
                f"has been measured): {size}, line with {dk.stored} stored electrons, strain {100.0 * strain:.2f} %")
        dot_in = "+".join(("material.height_nm", "diameter_nm", "T_design_K", "lambda_nm", "level_model",
                           "line_electrons"))
        return _with_calculated(em, g, dk, "InAs", 1.0, strain, "InAs", host, text, dot_in,
                                "+height_nm+diameter_nm+T_design_K+lambda_nm+level_model+line_electrons")


def build_entries(path: str = DATA_PATH) -> list:
    """Fresh DataMaterial entries from the yaml (for tests that want a private Registry)."""
    data = load_data(path)
    out = []
    for kind, m in data["materials"].items():
        dot = m.get("dot")                             # extra params: a level-solved dot (SolvedDot/InAsDotMaterial)
        host = m.get("inas_host")                      # InAs dot: the height is solved, not the composition
        if host is not None and host not in _dot_levels.INAS_HOSTS:
            raise ValueError(f"{kind}: unknown inas_host {host!r} (allowed: {', '.join(_dot_levels.INAS_HOSTS)})")
        helps = _INAS_HELP if host else _DOT_HELP if dot else {}
        specs = [_spec_from_leaf(n, m["params"][n], helps.get(n)) for n in _PARAMS]
        # devlib-p10e: the optional LO coupling lives in a separate `lo_phonon:` yaml section (the `params:` block
        # keeps exactly the core parameter set); entries without it get "no LO coupling"
        specs += [_spec_from_leaf(n, m.get("lo_phonon", {}).get(n, _OPTIONAL[n])) for n in _OPT_PARAMS]
        missing = set(m["params"]) - set(_PARAMS)
        if missing:
            raise ValueError(f"{kind}: unknown yaml params {sorted(missing)}")
        enums = _ENUMS
        if "gamma_T_model" in m:                       # per-kind default of the dephasing temperature model
            enums = tuple(replace(p, default=m["gamma_T_model"]) if p.name == "gamma_T_model" else p for p in _ENUMS)
        if kind in _INP_WIDE_KINDS:
            enums = tuple(replace(p, choices=p.choices + ("inp_wide",),
                                  help=p.help + r" inp_wide: the zero-phonon width 0.5 / 1.2 / 2.2 meV at 77 / 100 / 120 K "
                                  r"read from published whole lines of InP-family dots [E], never below lo_phonon.")
                          if p.name == "gamma_T_model" else p for p in enums)
        if kind in _LEVEL_KINDS:
            enums = enums + _LEVEL_ENUMS
        specs += [_spec_from_leaf(n, dot[n], helps.get(n)) for n in _DOT_PARAMS
                  if not (host and n == "x_ga")] if dot else []
        cls = InAsDotMaterial if host else SolvedDotMaterial if dot else DataMaterial
        out.append(cls(**({"inas_host": host} if host else {}), kind=kind, label=m["label"], summary=m["summary"],
                       params=tuple(specs) + (_BLINK,) + enums, refs=tuple(m.get("refs", ())),
                       status="ready", varshni=m["varshni"],
                       provides=frozenset({"X", "XX", "X+", "X-"})))
    return out


MATERIALS = build_entries()
for _e in MATERIALS:
    if _e.kind in REGISTRY.kinds("material"):
        REGISTRY.unregister("material", _e.kind)   # re-import / reload friendly
    register(_e)
