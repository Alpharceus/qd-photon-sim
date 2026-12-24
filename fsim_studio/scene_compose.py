"""Geometry descriptors for composed devices (3D viewport of the Composer workspace).

`describe(spec) -> dict` turns a composed spec (schema "fsim-composed/1") into a SceneSpec-style
descriptor ("fsim.scene/1", kind "device") that fsim_studio/web/js/viz3d draws with one of the
builders micropillar | open_cavity | bullseye | phc_waveguide | phc_cavity | mesa | photonic_nanowire | planar_dbr |
nitride_cavity | ridge_waveguide | lumped_cavity | hybrid_waveguide (R2-3D: every registered structure kind has one).  An unknown or
unsupported structure kind, or a spec that does not resolve, gives the fallback descriptor
(variant/builder "fallback2d"): the front end then shows the existing 2D view.

Three-layer rule (as scene.py): this module only reads the registries and the structure response's `extra` geometry (FX4), resolves the spec's leaves
(`compose.params.resolve_leaf` / `central`) and does unit-only arithmetic; the browser never
computes physics.  Numbers in `geometry` are one of

  * a resolved registry parameter (central value of a range, first alternative of a choice),
    listed in `geometry_src[key]` with `display_default: false` and the leaf's own tag, or
  * a derived display number (quarter-wave thickness lambda/4n, Gaussian-beam waist, equal-volume
    sphere ...): tag DR, `display_default: false`, `from` lists its inputs, or
  * a DISPLAY DEFAULT (`display_default: true`, tag A) where the registry has no such parameter
    (ring count of a bullseye, lattice constant of a photonic crystal, mesa height ...).  These are
    illustrative; the builders print them as [A] and the label list says so.

Configuration, not physics: the kind -> builder map, the display defaults and the world layout
live here and in the builders.  The route GET/POST /api/compose/scene is wired by the orchestrator
(api_compose.py is not part of this piece): call `describe(spec)` and return the dict.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

from fsim_core.compose import rates as rates_mod
from fsim_core.compose import registry as _registry
from fsim_core.compose import onehole_drive
from fsim_core.compose import oneway_drive
from fsim_core.compose import turnstile_drive
from fsim_core.compose.params import ParamSpec, central, resolve_leaf
from fsim_core.compose.spec import T_K_SPEC
from fsim_core.compose.types import dot_height_nm

SCHEMA = "fsim.scene/1"
FALLBACK = "fallback2d"
BUILDERS = ("micropillar", "open_cavity", "bullseye", "phc_waveguide", "phc_cavity", "mesa",
            "photonic_nanowire", "planar_dbr", "nitride_cavity", "ridge_waveguide", "lumped_cavity", "hybrid_waveguide")

# structure kind -> builder id (used when the registry entry's own `viz` is not a known builder).
KIND_BUILDER = {
    "micropillar": "micropillar",
    "open_cavity": "open_cavity",
    "cbg": "bullseye",
    "phc_waveguide": "phc_waveguide",
    "phc_cavity": "phc_cavity",
    "sil_mesa": "mesa",
    "mesa_reflector": "mesa",
    "bulk_planar": "mesa",
    "photonic_nanowire": "photonic_nanowire",
    "planar_dbr": "planar_dbr",
    "nitride_planar_cavity": "nitride_cavity",
    "edge_ridge": "ridge_waveguide",
    "generic_cavity": "lumped_cavity",
    "hybrid_waveguide": "hybrid_waveguide",
}

# generic_cavity is a lumped model; a spec may ask for an ILLUSTRATIVE display geometry through
# describe(spec, display={"display_as": ...}) (api_compose sets it from a paper card meta.display_as).
DISPLAY_AS = ("micropillar",)

# Display defaults: (key -> (value, why)).  Each is flagged display_default in `geometry_src`.
DISPLAY = {
    "micropillar": {
        "cavity_order": (1.0, "spacer = 1 lambda/n_high (the registry says the spacer is the high-index layer)"),
        "dot_frac": (0.5, "dot at the spacer centre (antinode); the registry has no dot depth"),
        "substrate_um": (1.0, "substrate thickness is not modelled; drawn as a broken plate"),
    },
    "open_cavity": {
        "fibre_d_um": (125.0, "standard single-mode fibre cladding diameter"),
        "fibre_core_um": (5.0, "single-mode core diameter, order of magnitude"),
        "fibre_len_um": (60.0, "drawn fibre length before the break"),
        "rim_clearance_frac": (0.5, "dimple radius chosen so the end-face rim sits L/2 above the planar mirror"),
        "dbr_pairs": (6, "planar DBR pairs drawn"),
        "n_high": (3.5, "GaAs-like high-index layer"),
        "n_low": (2.95, "AlAs-like low-index layer (same defaults as the micropillar entry)"),
        "membrane_n": (3.5, "membrane index for the lambda/n membrane that holds the dot"),
        "coating_um": (0.3, "fibre-side mirror coating thickness (illustrative)"),
        "chip_halfwidth_um": (80.0, "chip half-width drawn before the break"),
    },
    "bullseye": {
        "n_eff": (2.6, "effective index setting the Bragg period, period = lambda / n_eff"),
        "n_rings": (5, "number of grating rings"),
        "disk_over_period": (1.1, "centre-disk radius in units of the period"),
        "fill": (0.5, "ring (material) fraction of one period"),
        "h_over_lambda": (0.16, "membrane thickness in units of lambda"),
        "spacer_over_lambda": (0.3, "oxide spacer thickness in units of lambda"),
        "reflector": (True, "metal back reflector under the spacer"),
    },
    "phc": {
        "a_over_lambda": (0.26, "lattice constant in units of lambda (membrane PhC class value)"),
        "r_over_a": (0.3, "hole radius in units of the lattice constant"),
        "h_over_a": (0.6, "slab thickness in units of the lattice constant"),
        "dot_r_nm": (12.0, "dot drawn radius (the registry has no dot size)"),
        "n_slab": (3.4, "slab index used to turn V (lambda/n)^3 into a length"),
    },
    "phc_waveguide": {
        "n_cols_z": (17, "holes per row along the waveguide"),
        "n_rows": (4, "rows on each side of the missing row"),
    },
    "phc_cavity": {
        "cell": ("L3", "cavity type drawn: L3 (three missing holes) or H1 (one); override with describe(display=...)"),
        "n_cols": (15, "holes per row"),
        "n_rows": (5, "rows on each side of the cavity row"),
        "end_shift_over_a": (0.15, "outward shift of the two holes at the L3 ends (a common Q optimisation)"),
        "v_aspect": (2.0, "mode ellipsoid x : y aspect for the L3 mode (H1 uses 1.3)"),
    },
    "photonic_nanowire": {
        "length_um": (10.0, "wire height is not a model input; a typical photonic-nanowire height is drawn"),
        "flare_half_angle_deg": (5.0, "trumpet half-angle (adiabatic taper class value); the registry has only the top mode radius"),
        "flare_len_cap_frac": (0.6, "the flare never takes more than this fraction of the wire height"),
        "mirror_um": (0.3, "bottom mirror thickness (illustrative)"),
        "mirror_halfwidth_um": (1.6, "mirror plate half-width drawn before the break"),
        "dot_height_frac": (0.3, "dot at 0.3 of the wire height when the mirror phase is unknown"),
        "dot_height_over_lambda_n": (0.5, "mirror phase ok: the dot is on a field antinode; drawn lambda/(2 n_wire) above the mirror"),
    },
    "planar_dbr": {
        "lateral_um": (6.0, "lateral width drawn before the break: the 1-D model has no lateral extent"),
        "substrate_um": (1.0, "substrate thickness is not modelled; drawn as a broken plate"),
    },
    "nitride_cavity": {
        "n_high": (2.45, "GaN-like high-index layer (nitride DBR class value)"),
        "n_low": (2.15, "AlN-like low-index layer (nitride DBR class value)"),
        "N_top": (8, "top DBR pairs drawn (the entry has no pair counts)"),
        "N_bot": (12, "bottom DBR pairs drawn (the entry has no pair counts)"),
        "cavity_order": (1.0, "spacer = 1 lambda/n_high"),
        "dot_frac": (0.5, "dot at the spacer centre (the spatial_overlap default of the entry is 1: antinode)"),
        "mode_height_over_lambda_n": (0.5, "mode ellipsoid full height in units of lambda/n_high; its lateral radius follows from V"),
        "lateral_um": (4.0, "lateral width drawn before the break (the entry does not fix the post size)"),
        "substrate_um": (1.0, "substrate thickness is not modelled; drawn as a broken plate"),
    },
    "ridge_waveguide": {
        "front_len_um": (12.0, "length of the ridge drawn in front of the break (the full cavity is L)"),
        "back_len_um": (3.0, "length of the back stub drawn after the break"),
        "shoulder_nm": (1500.0, "etched shoulder width drawn each side of the ridge"),
        "substrate_um": (0.9, "substrate thickness is not modelled; drawn as a broken plate"),
    },
    "lumped_cavity": {
        "gap_um": (1.0, "mirror gap of the schematic: NOT a model quantity"),
        "plate_um": (2.4, "mirror plate diameter of the schematic: NOT a model quantity"),
    },
    "hybrid_waveguide": {
        "beam_back_um": (3.0, "III-V beam length drawn behind the dot (the model has no beam length: the guided rate is per unit length)"),
        "beam_front_um": (4.0, "full-width III-V beam length drawn between the dot and the taper start"),
        "taper_drawn_um": (6.0, "drawn taper length; the true taper length is in the label (lengths along the guide are compressed, the cross-section is true scale)"),
        "chip_drawn_um": (7.0, "chip guide length drawn after the taper, before the break; the true chip length is in the label"),
        "coupler_um": (2.0, "out-coupler (grating) length drawn at the chip end (illustrative)"),
        "lateral_um": (2.6, "chip half-width drawn either side of the guide"),
        "box_um": (1.0, "buried-oxide thickness drawn (the solver treats the oxide as semi-infinite)"),
        "dot_r_nm": (14.0, "dot drawn radius (the registry has no dot size)"),
    },
    "mesa": {
        "mesa_d_um": (5.0, "mesa diameter (the registry mesa entries hold only efficiency tables)"),
        "mesa_h_um": (2.0, "mesa height"),
        "slab_d_um": (16.0, "slab width drawn before the break (bulk_planar)"),
        "slab_h_um": (3.0, "slab thickness (bulk_planar)"),
        "sil_r_over_halfwidth": (1.2, "SIL radius in units of the mesa half-width (0.6 for the slab); a real SIL is ~ mm: not to scale"),
        "dot_depth_frac": (0.5, "dot depth, fraction of the mesa height from the top"),
        "reflector_um": (0.4, "metal reflector thickness (illustrative)"),
    },
}


class _Src:
    """Collects geometry numbers and their provenance."""

    def __init__(self, over=None):
        self.geometry, self.src, self.display = {}, {}, []
        self.over = dict(over or {})        # DISPLAY key -> Leaf from a parameter card's scene.geometry block
        self.used = set()

    def reg(self, key, value, leaf, path, ranged=None):
        self.geometry[key] = value
        self.src[key] = {"tag": leaf.tag, "display_default": False, "kind": "registry", "path": path,
                         "unit": leaf.unit, "source": leaf.source, "defaulted": bool(leaf.defaulted)}
        if leaf.kind == "range":
            self.src[key]["range"] = list(leaf.range)
        elif leaf.kind == "choice":
            self.src[key]["choice"] = list(leaf.choice)

    def derived(self, key, value, frm, unit, note=""):
        self.geometry[key] = value
        self.src[key] = {"tag": "DR", "display_default": False, "kind": "derived", "from": list(frm),
                         "unit": unit, "note": note}

    def disp(self, group, key, name=None, value=None):
        v, why = DISPLAY[group][key]
        v = v if value is None else value
        name = name or key
        if key in self.over:                # a card-sourced number replaces the display default and keeps its own tag
            leaf = self.over[key]
            self.used.add(key)
            self.geometry[name] = central(leaf)
            self.src[name] = {"tag": leaf.tag, "display_default": False, "kind": "card", "path": f"scene.geometry.{key}",
                              "unit": leaf.unit, "source": leaf.where or leaf.source, "defaulted": False,
                              "replaces_display_default": why}
            if leaf.kind == "range":
                self.src[name]["range"] = list(leaf.range)
            return self.geometry[name]
        self.geometry[name] = v
        self.src[name] = {"tag": "A", "display_default": True, "kind": "display", "why": why}
        self.display.append(name)
        return v


def _resolve_block(axis, blk, entry):
    """{name: (central value, Leaf)} for every ParamSpec of the entry (registry default when omitted)."""
    out = {}
    params = (blk or {}).get("params") or {}
    unknown = set(params) - {p.name for p in entry.params}
    if unknown:
        raise ValueError(f"{axis}.params: unknown {sorted(unknown)}")
    for p in entry.params:
        raw = params[p.name] if p.name in params else p.default
        leaf = resolve_leaf(raw, p, f"{axis}.{p.name}")
        out[p.name] = (central(leaf), leaf)
    return out


def _structure_extra(spec, sent, sblk, mblk):
    """The structure's own derived geometry numbers (StructureResponse.extra, FX4): built through the registry's
    material.build -> structure.response chain at the spec's central values, so the scene never re-derives them."""
    ment = _registry.get("material", mblk.get("kind"))
    T = spec.get("T_K")
    T_K = 5.0
    try:
        T_K = float(central(resolve_leaf(T, T_K_SPEC, "T_K")))
    except Exception:
        pass
    mv = {k: v[0] for k, v in _resolve_block("material", mblk, ment).items()}
    sv = {k: v[0] for k, v in _resolve_block("structure", sblk, sent).items()}
    em = ment.build(mv, T_K)
    return dict(getattr(sent.response(sv, em, T_K, 0.75), "extra", {}) or {})


def _structure_resp(spec, sent, sblk, mblk):
    """The structure's full response at the spec's central values (same chain as _structure_extra)."""
    ment = _registry.get("material", mblk.get("kind"))
    T_K = 5.0
    try:
        T_K = float(central(resolve_leaf(spec.get("T_K"), T_K_SPEC, "T_K")))
    except Exception:
        pass
    mv = {k: v[0] for k, v in _resolve_block("material", mblk, ment).items()}
    sv = {k: v[0] for k, v in _resolve_block("structure", sblk, sent).items()}
    return sent.response(sv, ment.build(mv, T_K), T_K, 0.75)


def _band(lam):
    """Spectral band of a wavelength (nm): "uv" (< 380), "visible" (380..700, drawn in true colour), "nir" (700..1260) or
    "telecom" (>= 1260: O to U band).  Only the visible band is drawn in true colour."""
    if lam is None or not math.isfinite(lam) or lam <= 0:
        return "unknown"
    if lam < 380.0:
        return "uv"
    if lam <= 700.0:
        return "visible"
    return "nir" if lam < 1260.0 else "telecom"


_COLOUR_LABEL = {"uv": "UV, false colour", "nir": "NIR, false colour", "telecom": "telecom, false colour",
                 "visible": "visible, true colour", "unknown": "wavelength unknown"}


def _false_colour(lam):
    return _band(lam) in ("uv", "nir", "telecom")


def _colour_label(lam):
    return _COLOUR_LABEL[_band(lam)]


def _catalog(spec):
    blob = json.dumps({a: (spec.get(a) if isinstance(spec, dict) else None) for a in ("material", "structure")},
                      sort_keys=True, default=str)
    return "FS-composed-" + hashlib.sha256(blob.encode()).hexdigest()[:6]


def _base(variant, title, spec, lam):
    return {"schema": SCHEMA, "kind": "device", "variant": variant, "builder": variant, "card": "composed",
            "title": title, "catalog_id": _catalog(spec), "units": {"length": "um"},
            "axes": {k: {"label": k, "unit": "um", "scale": 1, "badge": None} for k in "xyz"},
            "layers": [], "overlays": {"emission": {"lambda_nm": lam, "false_colour": _false_colour(lam), "band": _band(lam),
                                      "colour_label": _colour_label(lam)}},
            "scalars": {}, "labels": [], "notes": [], "provenance": {"calls": []}, "fallback": False}


class _Incompatible(Exception):
    """A declared material x structure incompatibility (response extra["incompatible"]): shown as its own reason."""


def _fallback(spec, reason, structure_kind=None, lam=None):
    d = _base(FALLBACK, f"composed device ({structure_kind or 'unknown structure'})", spec, lam)
    d["fallback"] = True
    d["reason"] = reason
    d["structure_kind"] = structure_kind
    d["labels"] = [f"no 3D view: {reason}"]
    return d


def _scalar(value, unit, leaf, label, note=None):
    s = {"value": value, "unit": unit, "tag": leaf.tag if leaf is not None else "A", "label": label}
    if note:
        s["note"] = note
    return s


def _layer(name, t_nm, role, tag, source, n=None, material=""):
    return {"name": name, "t_nm": t_nm, "role": role, "tag": tag, "source": source, "n": n, "material": material}


# ---------------------------------------------------------------- per-kind descriptors

def _micropillar(vals, lam, S, ex):
    d_um = vals["d_um"][0]
    n_top, n_bot = int(vals["N_top"][0]), int(vals["N_bot"][0])     # registry: fractional counts truncated
    nh, nl = vals["n_high"][0], vals["n_low"][0]
    S.reg("d_um", d_um, vals["d_um"][1], "structure.d_um")
    S.reg("N_top", n_top, vals["N_top"][1], "structure.N_top")
    S.reg("N_bot", n_bot, vals["N_bot"][1], "structure.N_bot")
    S.reg("n_high", nh, vals["n_high"][1], "structure.n_high")
    S.reg("n_low", nl, vals["n_low"][1], "structure.n_low")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    t_h, t_l = float(ex["t_high_nm"]), float(ex["t_low_nm"])       # from the structure response (FX4)
    S.derived("t_high_nm", t_h, ["material.lambda_nm", "structure.n_high"], "nm", "quarter wave lambda/4n (structure response)")
    S.derived("t_low_nm", t_l, ["material.lambda_nm", "structure.n_low"], "nm", "quarter wave lambda/4n (structure response)")
    order = S.disp("micropillar", "cavity_order")
    spacer = order * float(ex["spacer_unit_nm"])
    S.derived("spacer_nm", spacer, ["material.lambda_nm", "structure.n_high"], "nm", "cavity order x lambda/n_high")
    S.disp("micropillar", "dot_frac")
    sub = S.disp("micropillar", "substrate_um")
    top_nm, bot_nm = n_top * (t_h + t_l), n_bot * (t_h + t_l)
    total = top_nm + bot_nm + spacer
    S.derived("height_um", total / 1000.0, ["structure.N_top", "structure.N_bot", "structure.n_high",
                                           "structure.n_low", "material.lambda_nm"], "um", "pillar height (no substrate)")
    layers = [_layer("substrate", sub * 1000.0, "substrate", "A", "thickness not modelled"),
              _layer(f"bottom DBR ({n_bot} pairs)", bot_nm, "mirror", "DR", "N_bot x (lambda/4n_h + lambda/4n_l)"),
              _layer("spacer", spacer, "core", "DR", "lambda/n_high"),
              _layer(f"top DBR ({n_top} pairs)", top_nm, "mirror", "DR", "N_top x (lambda/4n_h + lambda/4n_l)")]
    labels = [f"quarter-wave layers lambda/4n: {t_h:.1f} nm (high), {t_l:.1f} nm (low), true scale",
              "substrate thickness not modelled", "dot depth in the spacer is a display default [A]"]
    return layers, labels, ["d_um", "N_top", "N_bot", "n_high", "n_low", "lambda_nm"]


def _open_cavity(vals, lam, S, ex):
    roc, L = vals["ROC_um"][0], vals["L_um"][0]
    S.reg("ROC_um", roc, vals["ROC_um"][1], "structure.ROC_um")
    S.reg("L_um", L, vals["L_um"][1], "structure.L_um")
    S.reg("mode", vals["mode"][0], vals["mode"][1], "structure.mode")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    fd = S.disp("open_cavity", "fibre_d_um")
    S.disp("open_cavity", "fibre_core_um")
    S.disp("open_cavity", "fibre_len_um")
    pairs = S.disp("open_cavity", "dbr_pairs")
    nh, nl = S.disp("open_cavity", "n_high"), S.disp("open_cavity", "n_low")
    mem_n = S.disp("open_cavity", "membrane_n")
    S.disp("open_cavity", "coating_um")
    S.disp("open_cavity", "chip_halfwidth_um")
    frac = S.disp("open_cavity", "rim_clearance_frac")
    lam_um = lam / 1000.0
    stable = roc > L > 0
    S.geometry["stable"] = bool(stable)
    S.src["stable"] = {"tag": "DR", "display_default": False, "kind": "derived", "from": ["structure.ROC_um", "structure.L_um"],
                       "unit": "", "note": "plano-concave stability 0 < L < ROC"}
    if stable and ex.get("waist_um") is not None:
        w0 = float(ex["waist_um"])                    # from the structure response (FX4)
        zr = math.pi * w0 * w0 / lam_um
        S.derived("waist_um", w0, ["material.lambda_nm", "structure.L_um", "structure.ROC_um"], "um",
                  "TEM00 waist on the planar mirror, w0^2 = (lambda/pi) sqrt(L (ROC - L)) (structure response)")
        S.derived("rayleigh_um", zr, ["waist_um", "material.lambda_nm"], "um", "z_R = pi w0^2 / lambda")
    else:
        S.geometry["waist_um"] = None
        S.geometry["rayleigh_um"] = None
        S.src["waist_um"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "um",
                             "note": "no stable mode: L >= ROC"}
    # dimple: spherical cap of radius ROC whose rim is `frac` x L closer to the chip than the apex
    sag = min(frac * L, roc * 0.9)
    a = math.sqrt(max(roc * roc - (roc - sag) ** 2, 0.0))
    S.derived("sag_um", sag, ["structure.L_um", "structure.ROC_um"], "um", "cap depth = rim_clearance_frac x L (display rule)")
    S.derived("dimple_radius_um", a, ["structure.ROC_um", "sag_um"], "um", "a^2 = ROC^2 - (ROC - sag)^2")
    S.derived("t_high_nm", lam / (4 * nh), ["material.lambda_nm"], "nm", "quarter wave, display index")
    S.derived("t_low_nm", lam / (4 * nl), ["material.lambda_nm"], "nm", "quarter wave, display index")
    S.derived("membrane_nm", lam / mem_n, ["material.lambda_nm"], "nm", "lambda/n membrane holding the dot")
    layers = [_layer("planar DBR", pairs * lam * (1 / (4 * nh) + 1 / (4 * nl)), "mirror", "A", "display pairs"),
              _layer("membrane", lam / mem_n, "core", "A", "lambda/n display"),
              _layer("vacuum gap L", L * 1000.0, "cladding", vals["L_um"][1].tag, "structure.L_um")]
    labels = ["fibre diameter, core, drawn length, planar-DBR pairs and the dimple radius are display defaults [A]",
              f"ROC {roc:g} um, cavity length {L:g} um (to the dimple apex), true scale",
              "mode drawn: TEM00 Gaussian envelope w(z) in the gap" if stable else "unstable cavity (L >= ROC): no mode drawn"]
    return layers, labels, ["ROC_um", "L_um", "waist_um", "lambda_nm"]


def _bullseye(vals, lam, S):
    S.reg("F_P", vals["F_P"][0], vals["F_P"][1], "structure.F_P")
    S.reg("Q", vals["Q"][0], vals["Q"][1], "structure.Q")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    n_eff = S.disp("bullseye", "n_eff")
    nr = S.disp("bullseye", "n_rings")
    dop = S.disp("bullseye", "disk_over_period")
    fill = S.disp("bullseye", "fill")
    h_l = S.disp("bullseye", "h_over_lambda")
    sp_l = S.disp("bullseye", "spacer_over_lambda")
    S.disp("bullseye", "reflector")
    period = lam / n_eff
    S.derived("period_nm", period, ["material.lambda_nm", "n_eff"], "nm", "Bragg period lambda / n_eff")
    S.derived("disk_radius_nm", dop * period, ["period_nm", "disk_over_period"], "nm")
    S.geometry["disk_over_period"] = dop
    S.derived("ring_width_nm", fill * period, ["period_nm", "fill"], "nm")
    S.derived("membrane_nm", h_l * lam, ["material.lambda_nm", "h_over_lambda"], "nm")
    S.derived("spacer_nm", sp_l * lam, ["material.lambda_nm", "spacer_over_lambda"], "nm")
    S.derived("trench_nm", (1.0 - fill) * period, ["period_nm", "fill"], "nm", "etched gap before each ring")
    S.derived("outer_radius_um", (dop * period + nr * period) / 1000.0,
              ["period_nm", "n_rings", "disk_over_period"], "um", "centre disk + N periods")
    layers = [_layer("back reflector", 100.0, "contact", "A", "display"),
              _layer("oxide spacer", sp_l * lam, "oxide", "A", "display"),
              _layer("membrane (rings)", h_l * lam, "core", "A", "display")]
    labels = ["ring count, period, centre disk, fill, membrane and spacer are display defaults [A]: the registry holds "
              "F_P, Q and an efficiency table only"]
    return layers, labels, ["F_P", "Q", "period_nm", "lambda_nm"]


def _phc_lattice(S, lam):
    a = S.disp("phc", "a_over_lambda") * lam
    S.geometry["a_nm"] = a
    S.src["a_nm"] = {"tag": "A", "display_default": True, "kind": "display", "why": "lattice constant = a/lambda x lambda"}
    S.display.append("a_nm")
    S.geometry["r_nm"] = S.disp("phc", "r_over_a", "r_over_a") * a
    S.src["r_nm"] = {"tag": "A", "display_default": True, "kind": "display", "why": "hole radius = r/a x a"}
    S.display.append("r_nm")
    S.geometry["h_nm"] = S.disp("phc", "h_over_a", "h_over_a") * a
    S.src["h_nm"] = {"tag": "A", "display_default": True, "kind": "display", "why": "slab thickness = h/a x a"}
    S.display.append("h_nm")
    S.disp("phc", "dot_r_nm")
    return a


def _phc_waveguide(vals, lam, S):
    ng, aeff = vals["n_g"][0], vals["A_eff_um2"][0]
    S.reg("n_g", ng, vals["n_g"][1], "structure.n_g")
    S.reg("A_eff_um2", aeff, vals["A_eff_um2"][1], "structure.A_eff_um2")
    S.reg("eta_coupler", vals["eta_coupler"][0], vals["eta_coupler"][1], "structure.eta_coupler")
    S.reg("eta_prop", vals["eta_prop"][0], vals["eta_prop"][1], "structure.eta_prop")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    a = _phc_lattice(S, lam)
    S.disp("phc_waveguide", "n_cols_z")
    S.disp("phc_waveguide", "n_rows")
    S.derived("mode_radius_nm", 1000.0 * math.sqrt(aeff / math.pi), ["structure.A_eff_um2"], "nm",
              "radius of the circle with the effective mode area A_eff")
    S.geometry["missing_rows"] = 1
    S.src["missing_rows"] = {"tag": "A", "display_default": True, "kind": "display", "why": "W1: one missing row"}
    S.display.append("missing_rows")
    layers = [_layer("PhC slab", S.geometry["h_nm"], "core", "A", "display a, r/a, h/a")]
    labels = ["lattice constant a, hole radius, slab thickness, row/column counts and the dot size are display defaults [A]",
              "guided-mode tube radius from A_eff (energy-normalised area, equal-area circle)"]
    return layers, labels, ["n_g", "A_eff_um2", "eta_coupler", "eta_prop", "lambda_nm"]


def _phc_cavity(vals, lam, S, display):
    q, v = vals["Q"][0], vals["V_lambda3"][0]
    S.reg("Q", q, vals["Q"][1], "structure.Q")
    S.reg("V_lambda3", v, vals["V_lambda3"][1], "structure.V_lambda3")
    S.reg("g_ueV", vals["g_ueV"][0], vals["g_ueV"][1], "structure.g_ueV")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    a = _phc_lattice(S, lam)
    n_slab = S.disp("phc", "n_slab")
    cell = S.disp("phc_cavity", "cell", value=display.get("cell"))
    if cell not in ("L3", "H1"):
        raise ValueError(f"display cell must be 'L3' or 'H1', got {cell!r}")
    S.disp("phc_cavity", "n_cols")
    S.disp("phc_cavity", "n_rows")
    S.disp("phc_cavity", "end_shift_over_a")
    # equal-volume ellipsoid of V (lambda/n)^3
    lam_n_um = lam / 1000.0 / n_slab
    vol = v * lam_n_um ** 3
    asp = S.disp("phc_cavity", "v_aspect", value=None if cell == "L3" else 1.3)
    # semi-axes (x, y, z) = (asp, 1, 0.6) k with 4/3 pi (asp*1*0.6) k^3 = V
    k = (vol * 3.0 / (4.0 * math.pi * asp * 0.6)) ** (1.0 / 3.0)
    S.derived("mode_semiaxes_um", [asp * k, k, 0.6 * k], ["structure.V_lambda3", "material.lambda_nm", "n_slab"], "um",
              "ellipsoid of volume V (lambda/n)^3 with display aspect (asp, 1, 0.6)")
    layers = [_layer("PhC slab", S.geometry["h_nm"], "core", "A", "display a, r/a, h/a")]
    labels = [f"{cell} cavity drawn (a display choice: the registry entry covers L3, H1 and nanobeam)",
              "lattice constant a, hole radius, slab thickness, counts and the dot size are display defaults [A]",
              "mode glow: ellipsoid of volume V (lambda/n)^3, n a display default"]
    return layers, labels, ["Q", "V_lambda3", "lambda_nm"]


def _mesa(kind, vals, lam, S):
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    if kind == "bulk_planar":
        n = vals["n"][0]
        S.reg("n", n, vals["n"][1], "structure.n")
        S.reg("sil", vals["sil"][0], vals["sil"][1], "structure.sil")
        S.reg("n_s", vals["n_s"][0], vals["n_s"][1], "structure.n_s")
        S.reg("mirror", bool(vals["mirror"][0]), vals["mirror"][1], "structure.mirror")
        mode, sil, mirror = "slab", vals["sil"][0], bool(vals["mirror"][0])
        d = S.disp("mesa", "slab_d_um")
        h = S.disp("mesa", "slab_h_um")
        S.geometry["d_um"], S.geometry["h_um"] = d, h
        if "slab_d_um" in S.over:
            S.src["d_um"] = dict(S.src["slab_d_um"])
        else:
            S.src["d_um"] = {"tag": "A", "display_default": True, "kind": "display", "why": "slab width drawn before the break"}
            S.display.append("d_um")
        if "slab_h_um" in S.over:
            S.src["h_um"] = dict(S.src["slab_h_um"])
        else:
            S.src["h_um"] = {"tag": "A", "display_default": True, "kind": "display", "why": "slab thickness"}
            S.display.append("h_um")
    else:
        mode = "mesa"
        sil = "hemi" if kind == "sil_mesa" else "none"
        mirror = kind == "mesa_reflector"
        d = S.disp("mesa", "mesa_d_um", "d_um")
        h = S.disp("mesa", "mesa_h_um", "h_um")
        S.geometry["n_s"] = 2.0
        S.src["n_s"] = {"tag": "A", "display_default": True, "kind": "display", "why": "SIL index used for the Weierstrass height"}
        S.display.append("n_s")
    S.geometry["mode"], S.geometry["sil"], S.geometry["mirror"] = mode, sil, mirror
    for key, why in (("mode", "mesa pillar or wide slab"), ("sil", "solid-immersion lens"), ("mirror", "metal back reflector")):
        if key not in S.src:
            S.src[key] = {"tag": "A", "display_default": True, "kind": "display", "why": f"{why} (set by the entry kind {kind})"}
            S.display.append(key)
    ratio = S.disp("mesa", "sil_r_over_halfwidth", value=0.6 if mode == "slab" else None)
    S.derived("sil_radius_um", ratio * d / 2.0 if sil != "none" else 0.0, ["d_um", "sil_r_over_halfwidth"], "um",
              "display rule: lens radius = ratio x half-width (a real SIL is ~mm)")
    ns = S.geometry["n_s"]
    S.derived("sil_height_um", (0.0 if sil == "none" else (S.geometry["sil_radius_um"] if sil == "hemi"
                                                          else S.geometry["sil_radius_um"] * (1.0 + 1.0 / ns))),
              ["sil_radius_um", "n_s"], "um", "hemisphere R; Weierstrass R (1 + 1/n_s)")
    S.disp("mesa", "dot_depth_frac")
    S.disp("mesa", "reflector_um")
    layers = []
    if mirror:
        layers.append(_layer("metal reflector", S.geometry["reflector_um"] * 1000.0, "contact", "A", "display"))
    layers.append(_layer("slab" if mode == "slab" else "mesa", h * 1000.0, "core", "A", "display"))
    labels = ["mesa/slab size, SIL radius, dot depth and reflector thickness are display defaults [A]",
              f"SIL not to scale: a real lens is ~mm across, drawn at {ratio:g} x the {mode} half-width"]
    return layers, labels, ["lambda_nm"]


# ---------------------------------------------------------------- R2-3D: the five remaining structure kinds

def _resp_derived(S, resp, keys=("kappa", "Q_eff", "eta_out")):
    """Response numbers a cavity readout shows (all DR: computed by the structure's own response())."""
    if "F_P" in keys:
        S.derived("F_P", float(resp.F_P), ["structure.*"], "", "structure response (additional Purcell rate ratio)")
    if "kappa" in keys:
        k = None if resp.kappa_meV is None else 1000.0 * float(resp.kappa_meV)
        S.derived("kappa_ueV", k, ["structure.*"], "ueV", "cavity linewidth from the structure response")
    if "Q_eff" in keys:
        q = None
        if resp.kappa_meV and resp.E_mode_meV:
            q = float(resp.E_mode_meV) / float(resp.kappa_meV)
        S.derived("Q_eff", q, ["structure.*"], "", "E_mode / kappa from the structure response")
    if "eta_out" in keys:
        S.derived("eta_out", float(resp.eta_out), ["structure.*"], "", "outcoupling from the structure response")


def _photonic_nanowire(vals, lam, S, ex):
    d_nm = vals["d_nm"][0]
    S.reg("d_nm", d_nm, vals["d_nm"][1], "structure.d_nm")
    S.reg("n_wire", vals["n_wire"][0], vals["n_wire"][1], "structure.n_wire")
    S.reg("taper_T", vals["taper_T"][0], vals["taper_T"][1], "structure.taper_T")
    S.reg("mirror_R", vals["mirror_R"][0], vals["mirror_R"][1], "structure.mirror_R")
    S.reg("mirror_phase_ok", bool(vals["mirror_phase_ok"][0]), vals["mirror_phase_ok"][1], "structure.mirror_phase_ok")
    S.reg("taper_mfr_nm", vals["taper_mfr_nm"][0], vals["taper_mfr_nm"][1], "structure.taper_mfr_nm")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    S.derived("mirror_field_r", float(ex["mirror_field_r"]), ["structure.mirror_R"], "", "|r| = sqrt(R) (structure response)")
    S.derived("V_number", float(ex["V_number"]), ["structure.d_nm", "structure.n_wire", "material.lambda_nm"], "",
              "HE11 V number (structure response)")
    S.derived("mode_radius_nm", float(ex["mode_field_radius_nm"]),
              ["structure.d_nm", "structure.n_wire", "structure.taper_mfr_nm"], "nm",
              "mode-field radius at the top facet: the taper's mfr, else the bare-wire Marcuse radius (structure response)")
    S.derived("beta_he11", float(ex["beta_he11"]), ["structure.d_nm", "structure.n_wire"], "", "HE11 coupling beta (structure response)")
    S.derived("upward_fraction", float(ex["upward_fraction"]), ["structure.mirror_R", "structure.mirror_phase_ok"], "",
              "upward collected fraction beta0 (structure response)")
    S.derived("rate_boost", float(ex["rate_boost"]), ["structure.mirror_R"], "", "standing-wave rate boost 1 + beta|r| (structure response)")
    L = S.disp("photonic_nanowire", "length_um")
    ang_deg = S.disp("photonic_nanowire", "flare_half_angle_deg")
    cap = S.disp("photonic_nanowire", "flare_len_cap_frac")
    S.disp("photonic_nanowire", "mirror_um")
    S.disp("photonic_nanowire", "mirror_halfwidth_um")
    trumpet = float(vals["taper_mfr_nm"][0]) > 0.0
    S.geometry["trumpet"] = bool(trumpet)
    S.src["trumpet"] = {"tag": "DR", "display_default": False, "kind": "derived", "from": ["structure.taper_mfr_nm"], "unit": "",
                        "note": "taper_mfr_nm > 0: the wire widens towards the top (trumpet); 0: needle"}
    r0 = d_nm / 2.0
    tan_a = math.tan(math.radians(ang_deg))
    r_top, flare = r0, 0.0
    if trumpet and float(vals["taper_mfr_nm"][0]) > r0:
        want = float(vals["taper_mfr_nm"][0])                       # top radius = the mode-field radius it must carry
        flare = min(cap * L, (want - r0) / 1000.0 / tan_a)
        r_top = r0 + flare * 1000.0 * tan_a                         # capped flare keeps the half angle
    S.derived("top_d_nm", 2.0 * r_top, ["structure.d_nm", "structure.taper_mfr_nm", "flare_half_angle_deg"], "nm",
              "display rule: trumpet top radius = taper mode-field radius, limited by the flare cap; needle: = d")
    S.derived("flare_len_um", flare, ["structure.taper_mfr_nm", "flare_half_angle_deg", "length_um"], "um",
              "display rule: (r_top - r)/tan(half angle), capped")
    nw = float(vals["n_wire"][0])
    if vals["mirror_phase_ok"][0]:
        S.disp("photonic_nanowire", "dot_height_over_lambda_n")
        S.geometry["dot_height_um"] = 0.5 * lam / nw / 1000.0
        S.src["dot_height_um"] = {"tag": "A", "display_default": True, "kind": "display",
                                  "why": "mirror_phase_ok: the dot is on a field antinode; drawn lambda/(2 n_wire) above the mirror"}
    else:
        fr = S.disp("photonic_nanowire", "dot_height_frac")
        S.geometry["dot_height_um"] = fr * L
        S.src["dot_height_um"] = {"tag": "A", "display_default": True, "kind": "display",
                                  "why": "mirror_phase_ok is false: the dot position is unknown; drawn at 0.3 of the wire height"}
    S.display.append("dot_height_um")
    layers = [_layer("bottom mirror", S.geometry["mirror_um"] * 1000.0, "contact", "A", "display thickness"),
              _layer("wire", L * 1000.0, "core", "A", "display height; diameter from the registry")]
    labels = [f"wire diameter {d_nm:g} nm drawn true scale; wire height, flare half angle, mirror size and dot height are display defaults [A]",
              ("trumpet: the top flares until its radius reaches the taper mode-field radius" if trumpet
               else "needle: no taper (taper_mfr_nm = 0), constant diameter"),
              ("mirror_phase_ok: dot drawn on a field antinode (coherent mirror boost)" if vals["mirror_phase_ok"][0]
               else "mirror phase unknown: incoherent power return, dot position not a model input")]
    return layers, labels, ["d_nm", "beta_he11", "upward_fraction", "V_number", "lambda_nm"]


def _planar_dbr(vals, lam, S, ex, resp):
    n_top, n_bot = int(vals["N_top"][0]), int(vals["N_bot"][0])
    S.reg("N_top", n_top, vals["N_top"][1], "structure.N_top")
    S.reg("N_bot", n_bot, vals["N_bot"][1], "structure.N_bot")
    for k in ("n_high", "n_low", "n_cavity", "n_substrate", "z_dot_frac"):
        S.reg(k, vals[k][0], vals[k][1], f"structure.{k}")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    t_h, t_l, sp = float(ex["t_high_nm"]), float(ex["t_low_nm"]), float(ex["spacer_nm"])
    S.derived("t_high_nm", t_h, ["material.lambda_nm", "structure.n_high"], "nm", "quarter wave lambda/4n (structure response)")
    S.derived("t_low_nm", t_l, ["material.lambda_nm", "structure.n_low"], "nm", "quarter wave lambda/4n (structure response)")
    S.derived("spacer_nm", sp, ["material.lambda_nm", "structure.n_cavity"], "nm", "lambda cavity: lambda/n_cavity (structure response)")
    S.derived("z_dot_nm", float(ex["z_dot_nm"]), ["structure.z_dot_frac", "structure.n_cavity", "material.lambda_nm"], "nm",
              "dot height above the spacer bottom: z_dot_frac x spacer (structure response)")
    S.disp("planar_dbr", "lateral_um")
    sub = S.disp("planar_dbr", "substrate_um")
    top_nm, bot_nm = n_top * (t_h + t_l), n_bot * (t_h + t_l)
    S.derived("height_um", (top_nm + bot_nm + sp) / 1000.0,
              ["structure.N_top", "structure.N_bot", "structure.n_high", "structure.n_low", "structure.n_cavity",
               "material.lambda_nm"], "um", "DBRs + spacer (no substrate)")
    S.geometry["mode"] = "planar_1d"
    S.src["mode"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "", "from": [],
                     "note": "1-D transfer-matrix model: no lateral confinement, no mode volume"}
    _resp_derived(S, resp, ("kappa", "eta_out"))
    S.derived("rate_factor", float(resp.F_bg), ["structure.*"], "",
              "angle-integrated total emission-rate factor planar_total_rate (structure response)")
    layers = [_layer("substrate", sub * 1000.0, "substrate", "A", "thickness not modelled"),
              _layer(f"bottom DBR ({n_bot} pairs)", bot_nm, "mirror", "DR", "N_bot x (lambda/4n_h + lambda/4n_l)"),
              _layer("spacer", sp, "core", "DR", "lambda/n_cavity"),
              _layer(f"top DBR ({n_top} pairs)", top_nm, "mirror", "DR", "N_top x (lambda/4n_h + lambda/4n_l)")]
    labels = ["unetched planar cavity: a 1-D transfer-matrix model, drawn as a wafer piece broken laterally",
              f"quarter-wave layers lambda/4n: {t_h:.1f} nm (high), {t_l:.1f} nm (low), true scale",
              "lateral width and substrate thickness are display defaults [A]"]
    return layers, labels, ["N_top", "N_bot", "kappa_ueV", "eta_out", "rate_factor", "lambda_nm"]


def _nitride_cavity(vals, lam, S, resp):
    for k in ("Q", "mode_volume_norm", "spatial_overlap", "eta_out", "T_track"):
        S.reg(k, vals[k][0], vals[k][1], f"structure.{k}")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    nh, nl = S.disp("nitride_cavity", "n_high"), S.disp("nitride_cavity", "n_low")
    n_top, n_bot = int(S.disp("nitride_cavity", "N_top")), int(S.disp("nitride_cavity", "N_bot"))
    order = S.disp("nitride_cavity", "cavity_order")
    S.disp("nitride_cavity", "lateral_um")
    sub = S.disp("nitride_cavity", "substrate_um")
    dot_frac = S.disp("nitride_cavity", "dot_frac")
    hfrac = S.disp("nitride_cavity", "mode_height_over_lambda_n")
    t_h, t_l = lam / (4.0 * nh), lam / (4.0 * nl)
    S.derived("t_high_nm", t_h, ["material.lambda_nm", "n_high"], "nm", "quarter wave, display index")
    S.derived("t_low_nm", t_l, ["material.lambda_nm", "n_low"], "nm", "quarter wave, display index")
    sp = order * lam / nh
    S.derived("spacer_nm", sp, ["material.lambda_nm", "n_high"], "nm", "cavity order x lambda/n_high")
    S.derived("z_dot_nm", dot_frac * sp, ["spacer_nm", "dot_frac"], "nm", "dot height above the spacer bottom (display)")
    top_nm, bot_nm = n_top * (t_h + t_l), n_bot * (t_h + t_l)
    S.derived("height_um", (top_nm + bot_nm + sp) / 1000.0, ["N_top", "N_bot", "n_high", "n_low", "material.lambda_nm"], "um",
              "DBRs + spacer (no substrate)")
    # equal-volume ellipsoid of V (lambda/n)^3: height from the display rule, lateral radius from V
    lam_n_um = lam / 1000.0 / nh
    vol = float(vals["mode_volume_norm"][0]) * lam_n_um ** 3
    c = 0.5 * hfrac * lam_n_um
    a = math.sqrt(3.0 * vol / (4.0 * math.pi * c))
    S.derived("mode_semiaxes_um", [a, a, c],
              ["structure.mode_volume_norm", "material.lambda_nm", "n_high", "mode_height_over_lambda_n"], "um",
              "ellipsoid of volume V (lambda/n)^3 with the display height")
    _resp_derived(S, resp, ("F_P", "kappa", "Q_eff"))
    S.geometry["mode"] = "ellipsoid"
    S.src["mode"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "", "from": [], "note": "equal-volume mode ellipsoid"}
    layers = [_layer("substrate", sub * 1000.0, "substrate", "A", "thickness not modelled"),
              _layer(f"bottom DBR ({n_bot} pairs)", bot_nm, "mirror", "A", "display pairs"),
              _layer("spacer", sp, "core", "A", "display order x lambda/n_high"),
              _layer(f"top DBR ({n_top} pairs)", top_nm, "mirror", "A", "display pairs")]
    labels = ["the entry models Q, V, overlap and outcoupling only: DBR pairs, indices, spacer order and post width are display defaults [A]",
              "mode glow: ellipsoid of volume V (lambda/n)^3 (V from the registry, height a display rule)",
              "tracked mode: E_cav follows the dot with temperature (not drawn)"]
    return layers, labels, ["Q", "mode_volume_norm", "F_P", "kappa_ueV", "eta_out", "lambda_nm"]


def _ridge_waveguide(vals, lam, S, resp):
    ex = resp.extra
    if ex.get("incompatible") or "stack" not in ex:
        raise _Incompatible(str(ex.get("incompatible") or "the ridge stack is unavailable for this material and wavelength"))
    for k in ("ridge_width_nm", "etch_depth_nm", "L_um", "alpha_cm", "R_back", "dot_position"):
        S.reg(k, vals[k][0], vals[k][1], f"structure.{k}")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    S.derived("stack_lambda_nm", float(ex["lambda_nm"]), ["material.lambda_nm", "structure.lambda_nm"], "nm",
              "wavelength of the stack's refractive indices: the structure's lambda_nm override, else the emitter's")
    stack = [dict(x) for x in ex["stack"]]
    total = sum(x["t_nm"] for x in stack)
    S.geometry["stack"] = stack
    S.src["stack"] = {"tag": "E", "display_default": False, "kind": "derived", "from": ["material.lambda_nm"], "unit": "nm",
                      "note": f"waveguide.ridge_stack_for(lambda), family {ex.get('stack_label') or ex.get('stack_family') or 'unknown'}: the stack the mode solve uses [E] (structure response)"}
    S.derived("total_nm", total, ["stack"], "nm", "stack height")
    S.derived("etch_floor_nm", max(total - float(vals["etch_depth_nm"][0]), 0.0), ["stack", "structure.etch_depth_nm"], "nm",
              "height of the etched floor above the stack bottom: total - etch depth")
    dot_c, y = 0.0, 0.0
    for x in stack:
        if x["is_dot"]:
            dot_c = y + x["t_nm"] / 2.0
        y += x["t_nm"]
    S.derived("dot_height_nm", dot_c, ["stack"], "nm", "centre of the dot layer above the stack bottom")
    S.derived("n_eff", float(ex["n_eff"]), ["structure.ridge_width_nm", "structure.etch_depth_nm"], "",
              "effective index of the ridge mode (structure response)")
    S.derived("wx_um", float(ex["wx_um"]), ["structure.ridge_width_nm", "structure.etch_depth_nm"], "um",
              "1/e^2 intensity radius, lateral (structure response)")
    S.derived("wy_um", float(ex["wy_um"]), ["structure.ridge_width_nm", "structure.etch_depth_nm"], "um",
              "1/e^2 intensity radius, vertical (structure response)")
    S.derived("T_facet", float(ex["T_facet"]), ["n_eff"], "", "facet power transmission (structure response)")
    _resp_derived(S, resp, ("F_P", "eta_out"))
    fl = S.disp("ridge_waveguide", "front_len_um")
    S.disp("ridge_waveguide", "back_len_um")
    S.disp("ridge_waveguide", "shoulder_nm")
    sub = S.disp("ridge_waveguide", "substrate_um")
    layers = [_layer("substrate", sub * 1000.0, "substrate", "A", "thickness not modelled")]
    for x in stack:
        role = "active" if x["is_dot"] else ("cladding" if "cladding" in x["name"] else "core")
        layers.append(_layer(x["name"].replace("_", " "), x["t_nm"], role, "E", f"waveguide.ridge_stack_for ({ex.get('stack_label') or ex.get('stack_family') or 'stack'})", x["n"], x["material"]))
    labels = [f"ridge {float(vals['ridge_width_nm'][0]):g} nm wide, etched {float(vals['etch_depth_nm'][0]):g} nm, true scale in all three axes",
              f"only the front {fl:g} um of the {float(vals['L_um'][0]):g} um ridge and a short back stub are drawn (break)",
              "guided mode: Gaussian-equivalent 1/e^2 intensity radii wx, wy from the effective-index solve",
              "drawn length, shoulder width and substrate thickness are display defaults [A]"]
    return layers, labels, ["ridge_width_nm", "F_P", "n_eff", "eta_out", "R_back", "lambda_nm"]


def _lumped_numbers(vals, resp, S):
    """The generic_cavity inputs and the response numbers it yields (no geometry exists)."""
    S.reg("F_P", float(vals["F_P"][0]), vals["F_P"][1], "structure.F_P")
    for k in ("detuning_ueV", "beta0"):
        S.reg(k, vals[k][0], vals[k][1], f"structure.{k}")
    _resp_derived(S, resp, ("kappa", "Q_eff", "eta_out"))


def _lumped_cavity(vals, lam, S, resp):
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    _lumped_numbers(vals, resp, S)
    S.disp("lumped_cavity", "gap_um")
    S.disp("lumped_cavity", "plate_um")
    S.geometry["lumped"] = True
    S.src["lumped"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "", "from": [],
                       "note": "this cavity is a lumped model: Purcell factor, kappa, beta, output efficiency; there is no geometry"}
    layers = [_layer("lumped mode", 1000.0, "core", "A", "schematic only, not a model quantity")]
    labels = ["NO GEOMETRY IN THIS MODEL: the cavity is lumped (Purcell factor, linewidth, detuning, coupling and output efficiency)",
              "mirror gap, plate size and the mode glow are a schematic, not to scale; no mode volume is modelled"]
    return layers, labels, ["F_P", "kappa_ueV", "Q_eff", "eta_out", "beta0", "lambda_nm"]


_HWG_REG = ("coupling", "platform", "beam_material", "w_beam_nm", "t_beam_nm", "w_sin_nm", "t_sin_nm", "t_ln_nm", "ln_profile",
            "ln_etch_nm", "w_ln_nm", "t_gap_nm", "ln_cut", "pol", "cladding", "eta_t_mode", "w_tip_nm", "L_taper_um",
            "L_chip_mm", "alpha_dB_cm", "f_dir_mode", "mirror_R", "eta_coupler_out", "F_bg", "pos_factor")
_HWG_ROLE = {"sin": "core", "ln": "core", "ox": "oxide"}


def _material_em(spec, mblk):
    """(em, T_K) of the spec's material at its central values (the same chain as _structure_resp)."""
    ment = _registry.get("material", mblk.get("kind"))
    T_K = 5.0
    try:
        T_K = float(central(resolve_leaf(spec.get("T_K"), T_K_SPEC, "T_K")))
    except Exception:
        pass
    mv = {k: v[0] for k, v in _resolve_block("material", mblk, ment).items()}
    return ment.build(mv, T_K), T_K


def _hybrid_waveguide(spec, sent, vals, lam, S, mblk):
    """III-V nanobeam on a SiN / LN chip: the cross-section the mode solver paints (hybrid_wg.chip_rects, true scale) and
    the taper / chip guide / out-coupler along the guide (compressed, display defaults). Geometry only: no mode solve here
    (the chain numbers come from the run and from POST /api/compose/hybrid)."""
    from fsim_core import hybrid_wg
    from fsim_core.compose import structures as _st
    em, T_K = _material_em(spec, mblk)
    why = _st.hybrid_waveguide_incompatibility(em, {"beam_material": vals["beam_material"][0]}, T_K)
    if why:
        raise _Incompatible(why)
    for k in _HWG_REG:
        val = vals[k][0]
        S.reg(k, val if isinstance(val, (str, bool)) else float(val), vals[k][1], f"structure.{k}")
    S.derived("lambda_nm", lam, ["material.lambda_nm"], "nm")
    chip, beam, pol, _res = _st.hybrid_waveguide_geometry(_st._V(sent, {k: v[0] for k, v in vals.items()}))
    rects, y_top = hybrid_wg.chip_rects(chip)
    big = 1e5
    S.geometry["rects"] = [{"material": str(r.material), "name": r.name, "x0": max(r.x0, -big), "x1": min(r.x1, big),
                            "y0": max(r.y0, -big), "y1": min(r.y1, big), "infinite": (r.x1 - r.x0) > big}
                           for r in rects]
    S.src["rects"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "nm",
                      "from": [f"structure.{k}" for k in _HWG_REG[1:15]],
                      "note": "the chip cross-section the mode solver paints (buried oxide, SiN strip, bonding oxide, LN film or "
                              "rib); infinite layers are drawn to the lateral display width"}
    S.derived("y_top_nm", float(y_top), ["rects"], "nm", "height of the surface the III-V beam sits on, above the buried oxide")
    S.derived("dot_y_nm", float(y_top) + 0.5 * beam.t_nm, ["y_top_nm", "structure.t_beam_nm"], "nm",
              "dot at the beam centre (the point where A_eff is evaluated)")
    prof = _st.hybrid_ln_profile(chip.platform, vals["ln_profile"][0]) if hasattr(_st, "hybrid_ln_profile") else str(vals["ln_profile"][0])
    S.geometry["ln_profile_resolved"] = prof
    S.src["ln_profile_resolved"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "",
                                    "from": ["structure.platform", "structure.ln_profile"],
                                    "note": "the LN profile the solve paints: 'auto' is a rib on tfln and a film on ln_on_sin"}
    S.geometry["has_ln"] = bool(chip.platform == "tfln" or (chip.platform == "ln_on_sin" and chip.t_ln_nm > 0))
    S.src["has_ln"] = {"tag": "DR", "display_default": False, "kind": "derived", "unit": "",
                       "from": ["structure.platform", "structure.t_ln_nm"], "note": "an LN layer is in the cross-section"}
    for k in DISPLAY["hybrid_waveguide"]:
        S.disp("hybrid_waveguide", k)
    plat = {"sin": "SiN strip", "tfln": "thin-film LN ridge", "ln_on_sin": "LN film on a SiN strip"}[chip.platform]
    layers = [_layer("buried oxide (SiO2)", S.geometry["box_um"] * 1000.0, "oxide", "A",
                     "display thickness; semi-infinite in the solve", material="SiO2")]
    for r in rects[1:]:
        mat = {"sin": "Si3N4", "ln": f"LiNbO3 ({chip.cut}-cut)", "ox": "SiO2"}.get(r.name, str(r.material))
        key = {"sin": "t_sin_nm", "ln": "t_ln_nm", "ox": "t_gap_nm"}.get(r.name, "platform")
        layers.append(_layer(mat, r.y1 - r.y0, _HWG_ROLE.get(r.name, "core"), vals[key][1].tag,
                             "chip cross-section of the mode solve", material=mat))
    layers.append(_layer(f"{beam.material} nanobeam", beam.t_nm, "active", vals["t_beam_nm"][1].tag,
                         "III-V beam on the chip surface", material=beam.material))
    labels = [f"{beam.material} nanobeam {beam.w_nm:g} x {beam.t_nm:g} nm on a {plat}; the cross-section is true scale",
              "lengths along the guide are compressed: beam, taper and chip lengths are display defaults [A]; the true taper "
              "and chip lengths are in the labels",
              r"photons: the animation sends a share $\beta$ into the beam mode, $f_{\mathrm{dir}}$ of it forward, "
              r"$\eta_{\mathrm t}$ through the taper and $\eta_{\mathrm{prop}}$ to the out-coupler; every share is the "
              "run's own number",
              "coupling off (counterfactual): the same dot with no guided-mode coupling; the chip chain is drawn greyed"]
    return layers, labels, ["w_beam_nm", "t_beam_nm", "L_taper_um", "L_chip_mm", "lambda_nm"]


def _illustrative_micropillar(spec, mblk, lam, S, vals, resp):
    """generic_cavity drawn as a micropillar (paper card meta.display_as): the registry micropillar defaults, all [A]."""
    ment = _registry.get("structure", "micropillar")
    S2 = _Src()
    layers, labels, _keys = _micropillar(_resolve_block("structure", {}, ment), lam, S2, _structure_extra(spec, ment, {}, mblk))
    why = "illustrative micropillar geometry (the cavity model is lumped): the registry micropillar default, not a model input"
    for k, v in S2.geometry.items():
        S.geometry[k] = v
        if k == "lambda_nm":
            S.src[k] = S2.src[k]
        else:
            S.src[k] = {"tag": "A", "display_default": True, "kind": "display", "why": why}
            S.display.append(k)
    _lumped_numbers(vals, resp, S)
    S.geometry["illustrative"] = True
    S.src["illustrative"] = {"tag": "A", "display_default": True, "kind": "display", "why": why}
    S.display.append("illustrative")
    layers = [dict(L_, tag="A", source="illustrative geometry (lumped model)") for L_ in layers]
    labels = ["illustrative geometry (the model is lumped): this micropillar is NOT a model input; only F_P, kappa, detuning, "
              "beta and eta_out are"] + [x for x in labels if "display default" not in x]
    return layers, labels, ["F_P", "kappa_ueV", "Q_eff", "eta_out", "lambda_nm"]


# ---------------------------------------------------------------- drive layer (R2 FIN2)
# A `drive` block on the descriptor: what the viewport draws for the spec's drive (pump beams in their wavelength
# colour or a labelled false colour, pulsed vs cw, contacts and a current path for electrical drives, a gate
# electrode for the Stark-gated laser).  Wavelengths are unit arithmetic on resolved registry numbers (E_L = E_X +
# Delta, paper convention Delta = omega_L - omega_X; positive = blue); where the registry has no pump wavelength
# (above-band, p-shell) the beam is a DISPLAY DEFAULT [A] and says so.  The browser never computes physics.
_EV_NM_MEV = 1239841.98          # h c in meV nm [V: CODATA 2018]
_ABOVE_BAND_MEV = 250.0          # display offset of an above-band pump over the dot line [A]
_P_SHELL_MEV = 40.0              # display offset of a p-shell pump over the s-shell line [A]
_OPTICAL_PULSED = ("resonant_pulse", "tpe", "phonon_assisted", "super", "dichromatic", "arp")
_DRIVE_KINDS = _OPTICAL_PULSED + ("cw_resonant", "above_band", "p_shell", "electrical_pulsed", "electrical_cw",
                                  "electrical_one_way", "electrical_one_hole", "stark_gated_resonant")

# one-hole source: calculated spacer thicknesses by barrier host, (n-type layer for a 5 ps electron contact,
# p-type well for a 30 ps hole fill) in nm [DR]
_ONEHOLE_SPACERS_NM = {"InAlAs": (4.3, 2.8), "InP": (5.9, 1.8)}


def _beam(role, lam_x, delta_mev, label, tag, extra_mev=0.0, **kw):
    e_x = _EV_NM_MEV / lam_x
    e_l = e_x + extra_mev + delta_mev
    lam = _EV_NM_MEV / e_l if e_l > 0 else float("nan")
    b = {"role": role, "lambda_nm": round(lam, 3), "band": _band(lam), "false_colour": _false_colour(lam),
         "colour_label": _colour_label(lam), "delta_meV": round(float(delta_mev), 6),
         "detuning_meV": round(float(delta_mev) + float(extra_mev), 6),
         "label": label, "tag": tag}
    b.update(kw)
    return b


def _emitter_rates(spec, mblk):
    """(material entry, resolved material values, T_K, emitter, rates) through the engine's own chain."""
    ment = _registry.get("material", mblk.get("kind"))
    T_K = float(central(resolve_leaf(spec.get("T_K"), T_K_SPEC, "T_K")))
    mv = {k: x[0] for k, x in _resolve_block("material", mblk, ment).items()}
    sblk = spec.get("structure") or {}
    sent = _registry.get("structure", sblk.get("kind"))
    sv = {k: x[0] for k, x in _resolve_block("structure", sblk, sent).items()}
    em = ment.build(mv, T_K)
    rt = rates_mod.combine(em, sent.response(sv, em, T_K, 0.75), T_K)
    return ment, mv, T_K, em, rt


def _reason(exc):
    """A refusal in plain words: a ValueError (every named physics refusal) speaks for itself."""
    return str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"


def _turnstile_f_rep(spec, dent, v, mblk):
    """Repetition rate (MHz) of the turnstile bias cycle (turnstile_drive.resolve)."""
    ment, _mv, T_K, em, rt = _emitter_rates(spec, mblk)
    return turnstile_drive.resolve(dent.plan(v, em, rt), em, rt, T_K, ment.kind).f_rep_MHz


def _drive_block(spec, lam, mblk):
    dblk = spec.get("drive") or {}
    kind = dblk.get("kind")
    out = {"kind": kind, "label": str(kind), "family": "none", "temporal": None, "beams": [], "electrical": None,
           "gate": None, "sweep": None, "pulse": None, "numbers": {}, "notes": []}
    if kind not in _DRIVE_KINDS:
        out["notes"].append("no drive visual for this drive kind")
        return out
    dent = _registry.get("drive", kind)
    out["label"] = dent.label
    vals = _resolve_block("drive", dblk, dent)
    v = {k: x[0] for k, x in vals.items()}

    def num(*names):
        for name in names:
            val, leaf = vals[name]
            out["numbers"][name] = {"value": val, "unit": leaf.unit, "tag": leaf.tag, "label": name.replace("_", " ")}

    def pulse(*names):
        num(*[n for n in names if n in vals])
        out["pulse"] = {"shape": v.get("shape"), "f_rep_MHz": v.get("f_rep_MHz"),
                        "fwhm_ps": v.get("fwhm_ps", v.get("fwhm1_ps")), "area_pi": v.get("area_pi", v.get("area1_pi"))}

    if kind in _OPTICAL_PULSED:
        out["family"], out["temporal"] = "optical", "pulsed"
        if kind == "resonant_pulse":
            pulse("fwhm_ps", "area_pi", "detuning_meV", "f_rep_MHz")
            out["beams"] = [_beam("pump", lam, v["detuning_meV"], "resonant pulse", "A")]
        elif kind == "tpe":
            pulse("fwhm_ps", "area_pi", "detuning_meV", "f_rep_MHz")
            dxx = None
            try:
                ment = _registry.get("material", mblk.get("kind"))
                mv = {k: x[0] for k, x in _resolve_block("material", mblk, ment).items()}
                dxx = float(ment.build(mv, 5.0).delta_xx_meV)     # E_XX - 2 E_X (negative = bound)
            except Exception:
                dxx = None
            half = (dxx / 2.0) if dxx is not None else 0.0
            out["beams"] = [_beam("pump", lam, v["detuning_meV"], "two-photon pump, 2 x photon energy = E_XX",
                                  "DR" if dxx is not None else "A", extra_mev=half, two_photon=True)]
            out["numbers"]["delta_xx_meV"] = {"value": dxx, "unit": "meV", "tag": "DR", "label": "E_XX - 2 E_X"}
        elif kind == "phonon_assisted":
            pulse("fwhm_ps", "area_pi", "detuning_meV", "f_rep_MHz")
            out["beams"] = [_beam("pump", lam, v["detuning_meV"], "phonon-assisted pump (blue of the line)", "A")]
        elif kind == "super":
            pulse("fwhm1_ps", "fwhm2_ps", "area1_pi", "area2_pi", "delta1_meV", "delta2_meV", "f_rep_MHz")
            out["beams"] = [_beam("pump 1", lam, v["delta1_meV"], "SUPER pulse 1", "V"),
                            _beam("pump 2", lam, v["delta2_meV"], "SUPER pulse 2", "V")]
        elif kind == "dichromatic":
            pulse("fwhm_ps", "area_pi", "delta_meV", "asymmetry", "f_rep_MHz")
            a = float(v["asymmetry"])
            out["beams"] = [_beam("blue component", lam, +v["delta_meV"], "dichromatic blue sideband", "V", weight=a / (1.0 + a)),
                            _beam("red component", lam, -v["delta_meV"], "dichromatic red sideband", "V", weight=1.0 / (1.0 + a))]
        else:   # arp
            pulse("fwhm_ps", "area_pi", "detuning_meV", "chirp_ps2", "f_rep_MHz")
            from fsim_core.compose.drives_phonon import arp_pulse_numbers
            from fsim_core import qd_gf
            sc, fwhm_c, kappa, s0 = arp_pulse_numbers(v["fwhm_ps"], v["chirp_ps2"])
            span = abs(qd_gf.HBAR * kappa) * fwhm_c              # meV swept across the chirped FWHM [DR]
            sgn = 1.0 if v["chirp_ps2"] >= 0 else -1.0
            b0 = _beam("sweep start", lam, v["detuning_meV"] - sgn * span / 2.0, "", "DR")
            b1 = _beam("sweep end", lam, v["detuning_meV"] + sgn * span / 2.0, "", "DR")
            out["beams"] = [_beam("pump", lam, v["detuning_meV"], "chirped pulse (ARP)", "A")]
            out["sweep"] = {"from_nm": b0["lambda_nm"], "to_nm": b1["lambda_nm"], "span_meV": round(span, 6),
                            "fwhm_chirped_ps": round(fwhm_c, 6), "direction": "rising" if sgn > 0 else "falling", "tag": "DR"}
    elif kind in ("cw_resonant", "above_band", "p_shell"):
        out["family"] = "optical"
        if kind == "cw_resonant":
            out["temporal"] = "cw"
            num("omega_ueV", "detuning_meV")
            out["beams"] = [_beam("pump", lam, v["detuning_meV"], "cw resonant laser", "A")]
        else:
            out["temporal"] = "cw" if v.get("cw") else "pulsed"
            pulse("f_rep_MHz", "window_ps")
            off, txt = (_ABOVE_BAND_MEV, "above-band pump") if kind == "above_band" else (_P_SHELL_MEV, "p-shell pump")
            out["beams"] = [_beam("pump", lam, 0.0, txt + " (wavelength is a display default)", "A", extra_mev=off,
                                  display_default=True)]
    elif kind == "stark_gated_resonant":
        out["family"], out["temporal"] = "stark_gated", "cw"
        num("det_off_meV", "det_on_meV", "t_gate_ps", "f_rep_MHz", "power_nW")
        out["pulse"] = {"shape": "rect", "f_rep_MHz": v["f_rep_MHz"], "fwhm_ps": v["t_gate_ps"], "area_pi": None}
        out["beams"] = [_beam("laser", lam, v["det_on_meV"], "cw laser, on resonance when the gate is on", "A")]
        out["gate"] = {"det_off_meV": v["det_off_meV"], "det_on_meV": v["det_on_meV"], "t_gate_ps": v["t_gate_ps"],
                       "f_rep_MHz": v["f_rep_MHz"], "tag": "A"}
    elif kind == "electrical_one_way":
        out["family"], out["temporal"] = "electrical", "pulsed"
        num("f_rep_MHz", "barrier_nm", "hold_ps", "layer_density_cm2", "layer_spacer_nm")
        out["pulse"] = {"shape": None, "f_rep_MHz": v["f_rep_MHz"], "fwhm_ps": None, "area_pi": None}
        pair = {"barrier_nm": v["barrier_nm"], "dot_height_nm": None, "tunnel_meV": None,
                "layer": {"density_cm2": v["layer_density_cm2"], "spacer_nm": v["layer_spacer_nm"]}
                if v["refill_model"] == "layer" else None,
                "electrons": 1 if v["injector"] == "one" else 2,
                "injector_U_factor": v["injector_U_factor"],
                "reservoir": {"thickness_nm": 8.0, "spacer_nm": 6.5, "density_cm2": v["well_density_cm2"],
                              "gate": v["injector"] == "one" or v["reservoir"] == "gated"}}
        try:
            ment, mv, _T, em, rt = _emitter_rates(spec, mblk)
            dp, _own, height, _w, _n = oneway_drive.pair_of(em, rt, v, ment.kind, dot_height_nm(em, mv))
            pair.update(dot_height_nm=height, tunnel_meV=dp.tunnel_meV)
        except Exception as e:                           # a refused dot pair must not break the device view
            out["notes"].append(f"injector coupling not available: {_reason(e)}")
        out["electrical"] = {"mechanism": oneway_drive.MECHANISM, "pair": pair, "steps": int(v["steps"]), "tag": "A"}
    elif kind == "electrical_one_hole":
        out["family"], out["temporal"] = "electrical", "pulsed"
        num("f_rep_MHz", "hop_ps", "contact_ps", "step_ps")
        out["pulse"] = {"shape": None, "f_rep_MHz": v["f_rep_MHz"], "fwhm_ps": None, "area_pi": None}
        pair = {"carrier": "hole", "stored": int(v["stored"]), "holes": 2 if v["holes"] == "two" else 1,
                "barrier_nm": None, "tunnel_meV": None, "dot_height_nm": None, "dot_diameter_nm": None, "host": None,
                "injector_diameter_nm": v["injector_diameter_nm"], "injector_height_nm": v["injector_height_nm"],
                "contact": {"time_ps": v["contact_ps"], "spacer_nm": None},
                "reservoir": {"spacer_nm": None, "gate": v["depletion_meV"] >= 0, "depletion_meV": v["depletion_meV"]}}
        try:
            ment, _mv, T_K, em, rt = _emitter_rates(spec, mblk)
            g = onehole_drive.pair_of(em, rt, v, T_K, ment.kind)          # needs no cavity
            pair.update(barrier_nm=g.barrier_nm, tunnel_meV=g.tunnel_ueV / 1000.0, dot_height_nm=g.height_nm,
                        dot_diameter_nm=g.diameter_nm, host=g.host)
            pair["contact"]["spacer_nm"], pair["reservoir"]["spacer_nm"] = _ONEHOLE_SPACERS_NM.get(g.host, (None, None))
        except Exception as e:                           # a refused dot pair must not break the device view
            out["notes"].append(f"injector coupling not available: {_reason(e)}")
        out["electrical"] = {"mechanism": onehole_drive.MECHANISM, "pair": pair, "tag": "A"}
    else:       # electrical_pulsed / electrical_cw
        out["family"] = "electrical"
        out["temporal"] = "pulsed" if kind == "electrical_pulsed" else "dc"
        el = {"mechanism": v["mechanism"], "T_junction_K": v.get("T_junction_K"), "tag": "A"}
        if kind == "electrical_pulsed" and v["mechanism"] == turnstile_drive.MECHANISM:
            # the period comes from the bias cycle (f_rep_MHz and I_uA are not turnstile inputs)
            el.update(protocol=v["turnstile_protocol"])
            out["pulse"] = {"shape": None, "f_rep_MHz": None, "fwhm_ps": None, "area_pi": None}
            try:
                f_rep = _turnstile_f_rep(spec, dent, v, mblk)
                out["pulse"]["f_rep_MHz"] = f_rep
                out["numbers"]["period_ns"] = {"value": 1e3 / f_rep, "unit": "ns", "tag": "DR", "label": "period ns"}
            except Exception as e:                       # a refused bias cycle must not break the device view
                out["notes"].append(f"turnstile period not available: {type(e).__name__}: {e}")
        elif kind == "electrical_pulsed":
            pulse("f_rep_MHz", "I_uA")
            el.update(I_uA=v.get("I_uA"), pump_profile=v.get("pump_profile"), t_rise_ps=v.get("t_rise_ps"))
        else:
            num("mu", "Z_drive_ohm")
            el.update(mu=v.get("mu"), Z_drive_ohm=v.get("Z_drive_ohm"), Z_junction_ohm=v.get("Z_junction_ohm"))
        out["electrical"] = el
    return out


# ---------------------------------------------------------------- entry point

def describe(spec, display=None) -> dict:
    """Geometry descriptor for a composed spec (dict, schema "fsim-composed/1").

    display: optional overrides of display defaults, {"cell": "H1"} (phc_cavity only) or {"display_as": "micropillar"}
    (generic_cavity only: draw an illustrative micropillar for the lumped model).
    Never raises for an unknown structure kind or an unresolvable leaf: returns the fallback descriptor."""
    display = dict(display or {})
    over_raw = display.pop("geometry", None)         # scene.geometry of a parameter card (describe_card)
    try:
        _registry.ensure_loaded()
        if not isinstance(spec, dict):
            return _fallback({}, "spec is not a mapping")
        sblk = spec.get("structure") or {}
        skind = sblk.get("kind")
        try:
            sent = _registry.get("structure", skind)
        except Exception:
            return _fallback(spec, f"unknown structure kind {skind!r}", skind)
        builder = sent.viz if sent.viz in BUILDERS else KIND_BUILDER.get(skind, FALLBACK)
        display_as = display.get("display_as")
        if display_as is not None:
            if skind != "generic_cavity" or display_as not in DISPLAY_AS:
                raise ValueError(f"display_as {display_as!r} is only valid for generic_cavity, one of {list(DISPLAY_AS)}")
            builder = display_as
        # emission wavelength: the material's resolved lambda_nm
        lam = None
        mblk = spec.get("material") or {}
        try:
            ment = _registry.get("material", mblk.get("kind"))
            mv = _resolve_block("material", mblk, ment)
            lam = float(mv["lambda_nm"][0]) if "lambda_nm" in mv else None
        except Exception:
            lam = None
        if builder == FALLBACK:
            return _fallback(spec, f"no 3D builder for structure kind {skind!r}", skind, lam)
        if lam is None or not math.isfinite(lam) or lam <= 0:
            return _fallback(spec, "material has no resolvable emission wavelength", skind, lam)
        vals = _resolve_block("structure", sblk, sent)
        S = _Src(_parse_overrides(over_raw))
        if display_as == "micropillar":
            layers, labels, keys = _illustrative_micropillar(spec, mblk, lam, S, vals, _structure_resp(spec, sent, sblk, mblk))
        elif builder == "micropillar":
            layers, labels, keys = _micropillar(vals, lam, S, _structure_extra(spec, sent, sblk, mblk))
        elif builder == "open_cavity":
            layers, labels, keys = _open_cavity(vals, lam, S, _structure_extra(spec, sent, sblk, mblk))
        elif builder == "bullseye":
            layers, labels, keys = _bullseye(vals, lam, S)
        elif builder == "phc_waveguide":
            layers, labels, keys = _phc_waveguide(vals, lam, S)
        elif builder == "phc_cavity":
            layers, labels, keys = _phc_cavity(vals, lam, S, display)
        elif builder == "photonic_nanowire":
            layers, labels, keys = _photonic_nanowire(vals, lam, S, _structure_extra(spec, sent, sblk, mblk))
        elif builder == "planar_dbr":
            layers, labels, keys = _planar_dbr(vals, lam, S, _structure_extra(spec, sent, sblk, mblk),
                                               _structure_resp(spec, sent, sblk, mblk))
        elif builder == "nitride_cavity":
            layers, labels, keys = _nitride_cavity(vals, lam, S, _structure_resp(spec, sent, sblk, mblk))
        elif builder == "ridge_waveguide":
            layers, labels, keys = _ridge_waveguide(vals, lam, S, _structure_resp(spec, sent, sblk, mblk))
        elif builder == "lumped_cavity":
            layers, labels, keys = _lumped_cavity(vals, lam, S, _structure_resp(spec, sent, sblk, mblk))
        elif builder == "hybrid_waveguide":
            layers, labels, keys = _hybrid_waveguide(spec, sent, vals, lam, S, mblk)
        else:
            layers, labels, keys = _mesa(skind, vals, lam, S)
        if set(S.over) - S.used:
            raise ValueError(f"scene.geometry {sorted(set(S.over) - S.used)} is not a display number of the {builder} builder")
    except _Incompatible as e:      # a named incompatibility is a reason, not an error
        return _fallback(spec, str(e), (spec.get("structure") or {}).get("kind"), lam)
    except Exception as e:          # an unresolved spec must not break the viewport
        return _fallback(spec if isinstance(spec, dict) else {}, f"{type(e).__name__}: {e}",
                         (spec.get("structure") or {}).get("kind") if isinstance(spec, dict) else None)
    d = _base(builder, f"{sent.label} - composed" + (", illustrative micropillar" if display_as else ""), spec, lam)
    d["structure_kind"] = skind
    d["material_kind"] = mblk.get("kind")
    d["geometry"] = copy.deepcopy(S.geometry)
    d["geometry_src"] = copy.deepcopy(S.src)
    d["display_defaults"] = sorted(set(S.display))
    d["layers"] = layers
    d["labels"] = labels + ["display defaults are illustrative [A]; registry and derived numbers are true scale"]
    scal = {}
    for k in keys:
        src = S.src.get(k, {})
        unit = src.get("unit", "")
        scal[k] = {"value": S.geometry.get(k), "unit": unit, "tag": src.get("tag", "A"), "label": k.replace("_", " "),
                   "display_default": bool(src.get("display_default"))}
    d["scalars"] = scal
    d["readout_keys"] = keys
    try:
        d["drive"] = _drive_block(spec, lam, mblk)
    except Exception as e:          # a drive that does not resolve must not break the device view
        d["drive"] = {"kind": (spec.get("drive") or {}).get("kind"), "family": "none", "temporal": None, "beams": [],
                      "electrical": None, "gate": None, "sweep": None, "pulse": None, "numbers": {},
                      "notes": [f"drive not drawn: {type(e).__name__}: {e}"]}
    d["provenance"] = {"calls": ["fsim_core.compose.registry", "fsim_core.compose.params.resolve_leaf/central"],
                       "structure_kind": skind, "material_kind": mblk.get("kind")}
    return d


# ---------------------------------------------------------------- display-only scenes for the Library parameter cards
# A parameter card (cards/<name>.yaml) may carry an optional `scene:` block naming the registry kinds that describe the
# paper's device, with the geometry numbers each carrying a tag (V/DR/E/A) and a `where`:
#
#   scene:
#     T_K:       {value, unit: K, tag, where}                  (optional)
#     material:  {kind, params: {name: {value|range, unit, tag, where}}}
#     structure: {kind, params: {...}}
#     drive:     {kind, params: {...}}                         (params optional)
#     geometry:  {<display key>: {value|range, unit, tag, where}}   (optional: replaces a display default, e.g. slab_d_um)
#     note:      "what was chosen and why it is the closest registry class"
#
# The block is DISPLAY-ONLY: no solver reads it and the card's parameter blocks are untouched.  Where no registry
# structure fits, the closest one is chosen and `note` says so; the note is shown in the 3D HUD.
SCENE_KEYS = ("T_K", "material", "structure", "drive", "geometry", "note")
SCENE_TAGS = ("V", "DR", "E", "A")
_TAG_ORDER = {t: i for i, t in enumerate(SCENE_TAGS)}


def _widest(tags):
    tags = [t for t in tags if t in _TAG_ORDER]
    return max(tags, key=_TAG_ORDER.get) if tags else "A"


def _leaf_problems(path, leaf):
    out = []
    if not isinstance(leaf, dict):
        return [f"{path}: a scene number must be a mapping {{value|range, unit, tag, where}}"]
    if leaf.get("tag") not in SCENE_TAGS:
        out.append(f"{path}: tag {leaf.get('tag')!r} not in {SCENE_TAGS}")
    if not str(leaf.get("where") or "").strip():
        out.append(f"{path}: missing `where` (where the number comes from)")
    if not any(k in leaf for k in ("value", "range", "choice")):
        out.append(f"{path}: needs value, range or choice")
    return out


def scene_leaves(block):
    """[(path, leaf)] for every tagged number of a scene block (T_K, axis params, geometry)."""
    out = []
    if not isinstance(block, dict):
        return out
    if "T_K" in block:
        out.append(("T_K", block["T_K"]))
    for ax in ("material", "structure", "drive"):
        for k, v in ((block.get(ax) or {}).get("params") or {}).items():
            out.append((f"{ax}.{k}", v))
    for k, v in (block.get("geometry") or {}).items():
        out.append((f"geometry.{k}", v))
    return out


def scene_tag_counts(block):
    """{V, DR, E, A: n} over the tagged numbers of a scene block."""
    c = {t: 0 for t in SCENE_TAGS}
    for _p, leaf in scene_leaves(block):
        if isinstance(leaf, dict) and leaf.get("tag") in c:
            c[leaf["tag"]] += 1
    return c


def scene_problems(block):
    """[] when `block` is a well-formed scene block (keys, kinds known to the registry, every number tagged with a
    valid tag and a `where`), else the list of problems."""
    if not isinstance(block, dict):
        return ["scene must be a mapping"]
    out = []
    extra = set(block) - set(SCENE_KEYS)
    if extra:
        out.append(f"unknown scene keys {sorted(extra)} (allowed: {list(SCENE_KEYS)})")
    for ax in ("material", "structure", "drive"):
        b = block.get(ax)
        if not isinstance(b, dict) or not isinstance(b.get("kind"), str):
            out.append(f"{ax}: needs a mapping with kind")
            continue
        if set(b) - {"kind", "params"}:
            out.append(f"{ax}: unknown keys {sorted(set(b) - {'kind', 'params'})}")
        try:
            _registry.ensure_loaded()
            ent = _registry.get(ax, b["kind"])
        except Exception:
            out.append(f"{ax}.kind {b['kind']!r} is not a registered {ax} kind")
            continue
        known = {p.name for p in ent.params}
        for k in (b.get("params") or {}):
            if k not in known:
                out.append(f"{ax}.params.{k}: not a parameter of {b['kind']}")
    if not str(block.get("note") or "").strip():
        out.append("note: required (the closest-class statement shown in the 3D HUD)")
    for p, leaf in scene_leaves(block):
        out += _leaf_problems(p, leaf)
    return out


def _override_leaf(key, raw):
    if not isinstance(raw, dict) or "unit" not in raw:
        raise ValueError(f"scene.geometry.{key}: needs a mapping with unit")
    spec = ParamSpec(key, raw["unit"], 0.0, tag="A", source="")
    return resolve_leaf(raw, spec, f"scene.geometry.{key}")


def _parse_overrides(raw):
    return {k: _override_leaf(k, v) for k, v in (raw or {}).items()}


def scene_spec(block):
    """(composed spec of schema fsim-composed/1, geometry overrides) described by a scene block."""
    probs = scene_problems(block)
    if probs:
        raise ValueError("; ".join(probs))
    spec = {"schema": "fsim-composed/1", "T_K": copy.deepcopy(block.get("T_K", 4.2)),
            "setup": {"kind": "lens_fibre_det", "params": {}}, "solver": "auto"}
    for ax in ("material", "structure", "drive"):
        spec[ax] = {"kind": block[ax]["kind"], "params": copy.deepcopy(block[ax].get("params") or {})}
    return spec, copy.deepcopy(block.get("geometry") or {})


def describe_card(name, block, meta=None):
    """Geometry descriptor for a parameter card's scene block (display only).

    Same descriptor as `describe`, with the card's note and the tag summary of the scene's numbers in the HUD labels,
    `param_card` / `card_scene` recording where it came from, and every DERIVED number (quarter-wave thicknesses,
    kappa, ...) re-tagged with the widest tag of the registry/card inputs of the scene (card rule: a derived number is
    only as good as its weakest input).  Never raises: a block that does not resolve gives the fallback descriptor."""
    try:
        spec, over = scene_spec(block)
    except Exception as e:                        # noqa: BLE001
        d = _fallback({}, f"scene block of {name}: {e}")
        d["param_card"] = name
        return d
    d = describe(spec, {"geometry": over} if over else None)
    d["param_card"] = name
    if d.get("fallback"):
        d["reason"] = f"scene block of {name}: {d.get('reason')}"
        d["labels"] = [f"no 3D view: {d['reason']}"]
        return d
    gs = d.get("geometry_src") or {}
    wide = _widest([v.get("tag") for v in gs.values() if v.get("kind") in ("registry", "card")])
    lam_tag = ((block["material"].get("params") or {}).get("lambda_nm") or {}).get("tag", "E")

    def _in_tag(ref):
        ref = str(ref)
        if ref.startswith("material."):
            return lam_tag
        key = ref.split(".", 1)[1] if ref.startswith("structure.") else ref
        if key == "*":
            return wide
        return (gs.get(key) or {}).get("tag") or wide

    for v in gs.values():          # a derived number is only as good as its weakest input
        if v.get("kind") == "derived":
            t = _widest(["DR"] + [_in_tag(r) for r in (v.get("from") or [])])
            if t != v.get("tag"):
                v["note"] = (v.get("note") or "") + f" [tag = widest of its inputs: {t}]"
            v["tag"] = t
    for k, sc in (d.get("scalars") or {}).items():
        if gs.get(k, {}).get("kind") == "derived":
            sc["tag"] = gs[k]["tag"]
    for ly in d.get("layers") or []:
        if ly.get("tag") == "DR" and _TAG_ORDER[wide] > _TAG_ORDER["DR"]:
            ly["tag"] = wide
    counts = scene_tag_counts(block)
    n = sum(counts.values())
    note = " ".join(str(block["note"]).split())
    tagline = ("scene numbers taken from the card: " + ", ".join(f"{t} {counts[t]}" for t in SCENE_TAGS)
               + f" ({n} in all); every other number is a registry default or an [A] display default")
    d["card_scene"] = {"card": name, "note": note, "tag_counts": counts, "n_tagged": n,
                       "kinds": {a: block[a]["kind"] for a in ("material", "structure", "drive")},
                       "geometry_overrides": sorted(over), "display_only": True, "derived_tag": wide}
    d["title"] = f"{name}: device scene ({str(d.get('title', '')).split(' - ')[0]})"
    d["labels"] = ["display-only scene of the paper's device (no solver reads it): " + note, tagline] + list(d.get("labels") or [])
    d["notes"] = list(d.get("notes") or []) + [note]
    return d
