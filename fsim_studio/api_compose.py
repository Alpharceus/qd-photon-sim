"""Composer and Papers workspaces: HTTP side of fsim_core.compose (devlib-p10, design 4.1).

Three-layer rule: nothing here is physics. Every number is the return value of a public
fsim_core.compose call (registry_payload, validate_spec, engine.estimate / series, papers.reproduce,
tiers.tiers_payload) or of the existing device.evaluate path through jobs.JobManager.submit_run.

Routes (registered by register(app) from server.create_app):
  GET  /api/compose/registry          registry_payload() + tiers_payload(), cached per fsim_core hash
  POST /api/compose/validate          {spec} -> {ok, solver, regime, issues, resolved, eta_s}
  POST /api/compose/run               {spec, mode: point|tsweep, T_grid?, name?} -> same body as POST /api/run
  POST /api/compose/series            {spec, path, values[], observables[]} -> job (series_job), cached
  POST /api/compose/pulse-end         {spec, phonons, radiative} -> job (pulse_end_job), cached: rho_XX at the end of the pulse window
                                      from |G><G| (about 2 s with phonons, so a job; 422 with the physics reason for a CW or unsupported design)
  GET  /api/compose/examples          class-example composed designs from cards/composed/*.yaml
  GET  /api/compose/tier/fock         fsim_core.compose.tiers.fock_card_to_spec() as a composed design
  GET|POST /api/compose/scene         fsim_studio.scene_compose.describe(spec) (501 while the module is absent)
  PUT|GET /api/compose/saved-run/<card>  the last run stored beside a saved composed card (<card>.run.json), with its spec hash
  POST /api/compose/hybrid            {spec} (structure hybrid_waveguide) -> job (hybrid_job), cached: every stage of the
                                      hybrid_wg chain for the ON state and the OFF counterfactual (StructureResponse.extra)
  POST /api/compose/mode_profile      {spec} (structure hybrid_waveguide) -> job (mode_profile_job), cached: |E|^2 maps of
                                      the III-V-on-chip section and of the chip section (fsim_core.modesolver.solve through
                                      the hybrid_wg cached solves) with the material outlines and n_eff, n_g, A_eff, Gamma_LN
  GET  /api/papers                    catalogue (fsim_core.compose.papers.list_papers)
  GET  /api/papers/<id>               card JSON + resolved device
  POST /api/papers/<id>/reproduce     job (reproduce_job), cache key = card sha256 + fsim_core hash
  GET  /api/papers/<id>/design        composed design at the central values ("Open in Composer")
  POST /api/papers/<id>/design        {item, argmax_full}: the same design with the leaves of an optimum item set to the
                                      item's argmax ("Open optimum in Composer"); argmax_full comes from the reproduce result

Job functions (exact entries in jobs.ALLOWED_CALLS):
  fsim_studio.api_compose:series_job      fsim_studio.api_compose:reproduce_job      fsim_studio.api_compose:pulse_end_job
  fsim_studio.api_compose:hybrid_job      fsim_studio.api_compose:mode_profile_job
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import re
import time

from . import CARDS, fsim_core_hash
from . import cache

MAX_SERIES_POINTS = 200
MAX_TSWEEP_POINTS = 31
MAX_OBSERVABLES = 16
PAPER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")
PAPERS_DIR = CARDS / "papers"
EXAMPLES_DIR = CARDS / "composed"
SERIES_FN = "fsim_studio.api_compose:series_job"
REPRODUCE_FN = "fsim_studio.api_compose:reproduce_job"
PULSE_END_FN = "fsim_studio.api_compose:pulse_end_job"
HYBRID_FN = "fsim_studio.api_compose:hybrid_job"
MODE_PROFILE_FN = "fsim_studio.api_compose:mode_profile_job"
HYBRID_KIND = "hybrid_waveguide"
MODE_MAP_MAX = (128, 96)          # (nx, ny) cap of a returned |E|^2 map: display only, the integrals use the full grid
CENTRAL_NOTE = "ranged leaves replaced by their declared central value (lin midpoint, log geometric mean); not a prediction"

SAVED_RUN_MAX_BYTES = 4_000_000
_REGISTRY_CACHE: dict = {}


class ComposeError(Exception):
    def __init__(self, message, status=400, **extra):
        super().__init__(message)
        self.message = message
        self.status = status
        self.extra = extra


# ------------------------------------------------------------------ optional modules (P6, P7)
def _optional(name: str):
    """fsim_core.compose.<name> or None while that module is not written yet."""
    try:
        return importlib.import_module(f"fsim_core.compose.{name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"fsim_core.compose.{name}":
            return None
        raise


def _need_papers():
    papers = _optional("papers")
    if papers is None:
        raise ComposeError("fsim_core.compose.papers is not available yet", 501)
    return papers


# ------------------------------------------------------------------ saved run (R2 finish, FIN1)
def spec_hash(spec) -> str:
    """12 hex digits of the sha256 of the canonical JSON of a composed spec (the key that ties a saved run to its design)."""
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _saved_run_path(name):
    from .api_cards import SLUG_RE, USER_CARDS
    if not isinstance(name, str) or not SLUG_RE.match(name) or len(name) > 80:
        raise ComposeError(f"invalid card name {name!r}", 400)
    if not (USER_CARDS / f"{name}.yaml").is_file():
        raise ComposeError(f"{name!r} is not a saved card; save the design first", 404)
    return USER_CARDS / f"{name}.run.json"


def put_saved_run(name, body) -> dict:
    """Store the run the Composer shows beside the saved card <name>. The spec the run was made from is hashed; the run is stored
    verbatim (a result the engine returned), never recomputed."""
    path = _saved_run_path(name)
    spec, run = body.get("spec"), body.get("run")
    if not isinstance(spec, dict) or not isinstance(run, dict):
        raise ComposeError("body must carry {spec, run} objects")
    from .api_cards import get_card
    # the hash is of the design as the card file now holds it (DeviceDesign.save/load may normalise the sent spec), so a later GET compares like with like
    doc = {"schema": "fsim-saved-run/1", "spec_hash": spec_hash(((get_card(name).get("design") or {}).get("composed")) or {}), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": run}
    text = json.dumps(doc, default=str)
    if len(text) > SAVED_RUN_MAX_BYTES:
        raise ComposeError("the run is too large to store with the design", 413)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"name": name, "spec_hash": doc["spec_hash"], "saved": True}


def get_saved_run(name) -> dict:
    """The stored run (or run: null), its spec hash, and whether the card's design still hashes to it."""
    from .api_cards import SLUG_RE, USER_CARDS, get_card
    if not isinstance(name, str) or not SLUG_RE.match(name) or len(name) > 80:
        raise ComposeError(f"invalid card name {name!r}", 400)
    path = USER_CARDS / f"{name}.run.json"
    if not (USER_CARDS / f"{name}.yaml").is_file():       # a shipped card (or none): nothing stored, and not an error the browser logs
        return {"name": name, "run": None, "spec_hash": None, "current_hash": None, "matches": False}
    now = spec_hash(((get_card(name).get("design") or {}).get("composed")) or {})
    if not path.is_file():
        return {"name": name, "run": None, "spec_hash": None, "current_hash": now, "matches": False}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"name": name, "run": None, "spec_hash": None, "current_hash": now, "matches": False}
    return {"name": name, "run": doc.get("run"), "spec_hash": doc.get("spec_hash"), "saved_at": doc.get("saved_at"),
            "current_hash": now, "matches": doc.get("spec_hash") == now}


# ------------------------------------------------------------------ pure helpers
def registry_payload_cached() -> dict:
    """registry_payload() with the tier list merged in (tiers_payload() when tiers.py exists)."""
    h = fsim_core_hash()
    hit = _REGISTRY_CACHE.get(h)
    if hit is None:
        from fsim_core.compose import registry
        registry.ensure_loaded()
        payload = registry.registry_payload()
        tiers = _optional("tiers")
        if tiers is not None and hasattr(tiers, "tiers_payload"):
            payload = dict(payload, tiers=tiers.tiers_payload())
        _REGISTRY_CACHE.clear()
        _REGISTRY_CACHE[h] = hit = payload
    return hit


def validate_payload(spec) -> dict:
    """validate_spec(spec) plus eta_s from engine.estimate (null when the spec cannot run)."""
    from fsim_core.compose import engine, validate_spec
    res = validate_spec(spec)
    out = dict(res)
    out["issues"] = list(res["issues"])
    out["eta_s"] = None
    if res["ok"]:
        try:
            out["eta_s"] = float(engine.estimate(spec, 1))
        except Exception as exc:  # noqa: BLE001 -- SolverUnavailable etc.: reported as an issue
            out["ok"] = False
            # a ValueError is a named physics refusal and speaks for itself
            msg = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            out["issues"].append({"level": "error", "path": "solver", "message": msg})
    return out


def _check_observables(observables) -> list:
    from fsim_core.compose import observables as obs_mod
    if not isinstance(observables, list) or not observables:
        raise ComposeError("observables must be a non-empty list of observable requests ('id' or 'id:convention')")
    if len(observables) > MAX_OBSERVABLES:
        raise ComposeError(f"at most {MAX_OBSERVABLES} observables per request")
    out = []
    for r in observables:
        if not isinstance(r, str):
            raise ComposeError(f"observable request {r!r} must be a string")
        try:
            oid, conv = obs_mod.parse_request(r)
            ob = obs_mod.get_observable(oid)
            convs = list(getattr(ob, "conventions", ()) or ())
            if ":" not in r and conv not in convs and len(convs) == 1:
                conv = convs[0]
            if convs and conv not in convs:
                raise ValueError(f"observable {oid!r} has no convention {conv!r}; known: {convs}; "
                                 f"ask for '{oid}:{convs[0]}'")
        except Exception as exc:  # noqa: BLE001
            raise ComposeError(f"bad observable request {r!r}: {exc}") from exc
        out.append(r)
    return out


def _valid_spec(body: dict):
    spec = body.get("spec")
    if not isinstance(spec, dict):
        raise ComposeError("body must carry spec: a composed spec object")
    res = validate_payload(spec)
    if not res["ok"]:
        raise ComposeError("invalid composed spec", 400, issues=res["issues"])
    return spec, res


def series_eta(spec, n: int) -> float:
    from fsim_core.compose import engine
    try:
        return float(engine.estimate(spec, n))
    except Exception:  # noqa: BLE001 -- advisory only
        return 0.0


def _card_path(paper_id: str):
    if not isinstance(paper_id, str) or not PAPER_ID_RE.match(paper_id):
        raise ComposeError(f"invalid paper id {paper_id!r}", 400)
    return PAPERS_DIR / f"{paper_id}.yaml"


def _card_sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_paper(paper_id: str):
    papers = _need_papers()
    path = _card_path(paper_id)
    if paper_id.startswith("_") or not path.is_file():
        raise ComposeError(f"no paper {paper_id!r}", 404)
    try:
        return papers.load_paper(path), path
    except Exception as exc:  # noqa: BLE001 -- PaperSchemaError carries a problem list
        problems = getattr(exc, "problems", None)
        raise ComposeError(f"paper {paper_id!r} failed to load: {exc}", 422,
                           **({"problems": list(problems)} if problems else {})) from exc


def _pget(paper, name, default=None):
    if hasattr(paper, name):
        return getattr(paper, name)
    raw = getattr(paper, "raw", None) or {}
    return raw.get(name, default)


def _reproduce_kwargs(paper_id: str, path) -> dict:
    return {"paper_id": paper_id, "card_sha256": _card_sha(path), "papers_dir": str(path.parent)}


def _reproduce_key(paper_id: str, path) -> str:
    return cache.make_key({"call": REPRODUCE_FN, "kwargs": _reproduce_kwargs(paper_id, path)})


def _last_outcome(paper_id: str, path):
    """Summary of the cached reproduce report for this exact card + core hash, else None."""
    rec = cache.get(_reproduce_key(paper_id, path))
    if rec is None:
        return None
    result = rec.get("result") or {}
    items = result.get("items")
    if not isinstance(items, list):
        report = result.get("report")
        items = report.get("items") if isinstance(report, dict) else None
    if not isinstance(items, list):
        return {"cached": True, "n_items": None, "n_match": None, "all_match": None}
    flags = [it.get("match") for it in items if isinstance(it, dict) and "match" in it]
    return {"cached": True, "n_items": len(items), "n_match": sum(1 for f in flags if f is True),
            "all_match": bool(flags) and all(f is True for f in flags)}


def paper_summary(paper, path) -> dict:
    meta = _pget(paper, "meta", {}) or {}
    device = _pget(paper, "device", {}) or {}
    repro = _pget(paper, "reproduce", []) or []
    classes = {"C": 0, "M": 0, "T": 0, "P": 0, "R": 0}
    for it in repro:
        c = it.get("class") if isinstance(it, dict) else None
        if c in classes:
            classes[c] += 1
    kinds = {a: ((device.get(a) or {}).get("kind") if isinstance(device.get(a), dict) else None)
             for a in ("material", "structure", "drive")}
    return {"id": meta.get("id"), "cite": meta.get("cite"), "read_level": meta.get("read_level"),
            "summary": meta.get("summary"), "kinds": kinds, "classes": classes, "n_items": len(repro),
            "last_outcome": _last_outcome(meta.get("id") or path.stem, path)}


def _param_spec(axis, kind, name):
    """The ParamSpec of `name` on a registered axis entry (T_K for axis None), or None when unknown."""
    try:
        if axis is None:
            from fsim_core.compose.spec import T_K_SPEC
            return T_K_SPEC
        from fsim_core.compose import registry
        registry.ensure_loaded()
        return registry.REGISTRY.get(axis, kind).param(name)
    except Exception:  # noqa: BLE001 -- unknown kind/param: validation reports it, the collapse stays best-effort
        return None


def _collapse_leaf(leaf, axis=None, kind=None, name=None):
    """A ranged / choice leaf mapping -> a value leaf at its declared central value; others unchanged.
    Ranged leaves go through params.resolve_leaf + params.central, so a log-scale ParamSpec gives the geometric mean
    exactly as the engine does (R2 finding 8)."""
    if not isinstance(leaf, dict):
        return leaf, False
    if "range" in leaf:
        pspec = _param_spec(axis, kind, name)
        c = None
        if pspec is not None:
            try:
                from fsim_core.compose import params as _params
                c = _params.central(_params.resolve_leaf(leaf, pspec, name or "T_K"))
            except ValueError:
                c = None
        if c is None:
            lo, hi = (float(x) for x in leaf["range"])
            c = math.sqrt(lo * hi) if leaf.get("scale") == "log" and lo > 0 and hi > 0 else 0.5 * (lo + hi)
        out = {k: v for k, v in leaf.items() if k not in ("range", "scale")}
        out["value"] = c
        return out, True
    if "choice" in leaf:
        out = {k: v for k, v in leaf.items() if k != "choice"}
        out["value"] = list(leaf["choice"])[0]
        return out, True
    return leaf, False


_HINT_CACHE: dict = {}


def _leaf_value(leaf, axis=None, kind=None, name=None):
    """The central value of a card/spec leaf (value, or the central value of a range, or the first choice)."""
    leaf, _hit = _collapse_leaf(leaf, axis, kind, name)
    return leaf.get("value") if isinstance(leaf, dict) else leaf


def _same_value(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def _display_hint_cards() -> list:
    """[(material kind, structure kind, {param: central value}, display_as, card id)] for the paper cards that carry
    meta.display_as (an illustrative 3D geometry for a lumped structure, R2-3D); re-read when a card file changes."""
    import yaml
    files = sorted(PAPERS_DIR.glob("*.yaml"))
    sig = tuple((f.name, f.stat().st_mtime_ns) for f in files)
    if _HINT_CACHE.get("sig") == sig:
        return _HINT_CACHE["cards"]
    out = []
    for f in files:
        if f.name.startswith("_"):
            continue
        try:
            doc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            da = (doc.get("meta") or {}).get("display_as")
            dev = doc.get("device") or {}
            if not da:
                continue
            st = dev.get("structure") or {}
            out.append(((dev.get("material") or {}).get("kind"), st.get("kind"),
                        {k: _leaf_value(v, "structure", st.get("kind"), k) for k, v in (st.get("params") or {}).items()},
                        da, f.stem))
        except Exception:  # noqa: BLE001 -- a broken card must not break the scene route
            continue
    _HINT_CACHE.update(sig=sig, cards=out)
    return out


def display_hint(spec):
    """{"display_as": X} when `spec` is (the central design of) a paper card whose meta.display_as names an illustrative
    geometry for its lumped structure; else None.  The composer posts only the spec, so the hint is recovered by matching
    the material kind and the structure kind + parameters against the cards.  Editing a structure parameter drops the
    hint (the lumped schematic is shown); when several cards match, they must agree."""
    try:
        st = spec.get("structure") or {}
        mat = (spec.get("material") or {}).get("kind")
        post = {k: _leaf_value(v, "structure", st.get("kind"), k) for k, v in (st.get("params") or {}).items()}
        hits = set()
        for m, k, params, da, _cid in _display_hint_cards():
            if m == mat and k == st.get("kind") and params and all(n in post and _same_value(post[n], v) for n, v in params.items()):
                hits.add(da)
        return {"display_as": hits.pop()} if len(hits) == 1 else None
    except Exception:  # noqa: BLE001
        return None


def central_design(paper_id: str, device: dict) -> dict:
    spec = copy.deepcopy(device)
    collapsed = []
    spec["T_K"], hit = _collapse_leaf(spec["T_K"], None, None, "T_K")
    if hit:
        collapsed.append("T_K")
    for axis in ("material", "structure", "drive", "setup"):
        params = (spec.get(axis) or {}).get("params") or {}
        for name in list(params):
            params[name], hit = _collapse_leaf(params[name], axis, spec[axis].get("kind"), name)
            if hit:
                collapsed.append(f"{axis}.{name}")
    return {"design": {"name": f"paper-{paper_id}", "platform": "composed", "composed": spec},
            "paper": paper_id, "collapsed": collapsed, "note": CENTRAL_NOTE}


def _optimum_leaf_paths(entry: dict) -> list:
    """The device leaf paths an optimum entry moves (scan paths, derive targets, overrides)."""
    o = entry.get("optimum") or {}
    paths = [sv["path"] for sv in o.get("scan") or [] if sv.get("path")]
    paths += [d["path"] for d in o.get("derive") or [] if d.get("path")]
    paths += list((o.get("overrides") or {}).keys())
    return list(dict.fromkeys(paths))


def _optimum_source(paper, entry: dict):
    """The optimum entry whose argmax `entry` reports (itself, or the `of` entry of an at_optimum item)."""
    if entry.get("mode") == "optimum":
        return entry
    if entry.get("mode") == "at_optimum":
        return next((e for e in _pget(paper, "reproduce", []) or [] if e.get("item") == entry.get("of") and e.get("mode") == "optimum"), None)
    return None


def _argmax_full(paper, entry: dict):
    """{leaf path: unrounded value} at the argmax of the optimum behind `entry`, read from the optimum module's cache
    (the search just ran in this process); None when unavailable."""
    from fsim_core.compose import optimum as _opt
    src = _optimum_source(paper, entry)
    if src is None:
        return None
    key = (paper.id, src["item"], json.dumps(paper.device, sort_keys=True, default=str),
           json.dumps(src.get("optimum") or {}, sort_keys=True, default=str))
    res = _opt._CACHE.get(key)
    if not res:
        return None
    vals = res["values"]
    return _leaf_values(vals, src)


def _leaf_values(vals: dict, src: dict) -> dict:
    """The moved leaves of an optimum entry from a full value dict: numbers as floats, choice leaves (drive.shape) as text."""
    return {p: (str(vals[p]) if isinstance(vals[p], str) else float(vals[p])) for p in _optimum_leaf_paths(src) if p in vals}


def _optimum_leaf_meta(src: dict) -> dict:
    """{leaf path: {unit, tag, where|source}} the optimum entry declares for the leaves it moves (scan, derive, overrides)."""
    o = src.get("optimum") or {}
    meta = {}
    for d in [*(o.get("derive") or []), *(sv for sv in o.get("scan") or [] if sv.get("path"))]:
        meta[d["path"]] = {k: d[k] for k in ("unit", "tag", "where", "source") if d.get(k) is not None}
    for path, leaf in (o.get("overrides") or {}).items():
        meta[path] = {k: leaf[k] for k in ("unit", "tag", "where", "source") if leaf.get(k) is not None}
    return meta


def optimum_design(paper_id: str, device: dict, argmax_full: dict, src: dict = None) -> dict:
    """central_design with the optimum's moved leaves set to their argmax values (the leaf keeps its tag and where; a leaf the
    card does not list, such as a registry default, is added with the provenance the optimum entry declares for it)."""
    meta = _optimum_leaf_meta(src or {})
    out = central_design(paper_id, device)
    spec = out["design"]["composed"]
    applied = []
    for path, value in argmax_full.items():
        axis, _, name = str(path).partition(".")
        params = (spec.get(axis) or {}).get("params") if axis in ("material", "structure", "drive", "setup") else None
        if not isinstance(params, dict):
            raise ComposeError(f"argmax leaf {path!r} is not a leaf of this device", 400)
        if name not in params:
            if path not in meta:
                raise ComposeError(f"argmax leaf {path!r} is not a leaf of this device", 400)
            params[name] = dict(meta[path])
        if isinstance(value, str):
            val = value                                    # a choice leaf of the optimum's overrides (e.g. drive.shape)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            val = float(value)
        else:
            raise ComposeError(f"argmax leaf {path!r} must be a finite number or a choice name", 400)
        leaf = params[name]
        if isinstance(leaf, dict):
            params[name] = {**{k: v for k, v in leaf.items() if k not in ("range", "scale", "choice")}, "value": val}
        else:
            params[name] = val
        applied.append(path)
    out["argmax_applied"] = applied
    def _shown(path):
        axis, _, name = path.partition(".")
        ps = _param_spec(axis, (spec.get(axis) or {}).get("kind"), name)
        return f"${ps.tex}$" if ps is not None and getattr(ps, "tex", None) else name.replace("_", " ")
    out["note"] = ("Set to the maximum over the paper's scan window: " + ", ".join(_shown(p) for p in applied) + ". "
                   "The Composer's headline readouts are the engine's periodic fixed point; the paper's number is the occupation at the end of the pulse "
                   "window from the ground state, which the Pulse-end occupation panel in Results computes (phonon and decay switches preset from the paper item).")
    return out


def list_examples() -> list:
    """[{name, label, summary, kinds, design}] for every cards/composed/*.yaml (sorted by file name)."""
    import yaml
    out = []
    for path in sorted(EXAMPLES_DIR.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        design = doc["design"]
        meta = doc.get("meta") or {}
        spec = design["composed"]
        out.append({"name": design.get("name", path.stem), "label": meta.get("label", path.stem),
                    "summary": meta.get("summary", ""),
                    "kinds": {a: spec[a]["kind"] for a in ("material", "structure", "drive", "setup")},
                    "design": {"name": design.get("name", path.stem), "platform": "composed", "composed": spec}})
    return out


def fock_design() -> dict:
    """The 4 K Fock source card mapped onto a composed spec (tiers.fock_card_to_spec)."""
    tiers = _optional("tiers")
    if tiers is None or not hasattr(tiers, "fock_card_to_spec"):
        raise ComposeError("fsim_core.compose.tiers.fock_card_to_spec is not available", 501)
    return {"design": {"name": "fock-source-4K", "platform": "composed", "composed": tiers.fock_card_to_spec()},
            "tier": "fock", "note": "Fock 4 K resonant source card mapped onto the generic engine"}


# ------------------------------------------------------------------ job bodies (run in the pool)
def series_job(spec, path, values, observables):
    from fsim_core.compose import engine
    res = engine.series(spec, path, [float(v) for v in values], list(observables))
    return {"series": res, "spec_path": path, "n": len(values)}


def pulse_end_job(spec, phonons=True, radiative=True):
    from fsim_core.compose import optimum
    return optimum.pulse_end_occupation(spec, bool(phonons), bool(radiative))


# ------------------------------------------------------------------ hybrid waveguide (wg-ui-2)
_TAG_ORDER = {"V": 0, "DR": 1, "E": 2, "A": 3}
_HWG_GEOM_KEYS = ("platform", "beam_material", "w_beam_nm", "t_beam_nm", "w_sin_nm", "t_sin_nm", "t_ln_nm", "ln_profile",
                  "ln_etch_nm", "w_ln_nm", "t_gap_nm", "ln_cut", "pol", "cladding", "dn_sin", "res_nm")


def _hybrid_parts(spec):
    """(sent, structure values, Leaf map, em, T_K, lambda_nm) of a hybrid_waveguide spec at its central values."""
    from fsim_studio import scene_compose as sc
    from fsim_core.compose import registry
    registry.ensure_loaded()
    sblk, mblk = spec.get("structure") or {}, spec.get("material") or {}
    if sblk.get("kind") != HYBRID_KIND:
        raise ValueError(f"structure kind must be {HYBRID_KIND}, got {sblk.get('kind')!r}")
    sent = registry.get("structure", HYBRID_KIND)
    vals = sc._resolve_block("structure", sblk, sent)
    em, T_K = sc._material_em(spec, mblk)
    return sent, {k: v[0] for k, v in vals.items()}, {k: v[1] for k, v in vals.items()}, em, T_K, float(em.lambda_nm)


def _widest(tags):
    tags = [t for t in tags if t in _TAG_ORDER]
    return max(tags, key=_TAG_ORDER.get) if tags else "A"


def hybrid_job(spec):
    """Every stage of the hybrid_wg chain for the spec's geometry: the ON state and the OFF counterfactual, both from ONE
    StructureResponse (extra["on"], extra["off"]), plus the response notes and the widest tag of the geometry inputs."""
    sent, sv, leaves, em, T_K, lam = _hybrid_parts(spec)
    try:
        resp = sent.response(sv, em, T_K, 0.75)
    except ValueError as err:             # an input the structure refuses (e.g. a taper tip wider than the beam): its own reason
        return {"kind": HYBRID_KIND, "lambda_nm": lam, "T_K": T_K, "coupling": int(float(sv["coupling"])), "incompatible": str(err)}
    ex = dict(getattr(resp, "extra", {}) or {})
    out = {"kind": HYBRID_KIND, "lambda_nm": lam, "T_K": T_K, "coupling": int(float(sv["coupling"])),
           "geometry_tag": _widest([leaves[k].tag for k in _HWG_GEOM_KEYS if k in leaves]),
           "F_bg_tag": leaves["F_bg"].tag, "notes": list(resp.notes or ()), "tag_floor": getattr(resp, "tag_floor", None)}
    if ex.get("incompatible") or "on" not in ex:
        out["incompatible"] = str(ex.get("incompatible") or (resp.notes or ["the chain did not resolve"])[0])
        return out
    out.update(on=ex["on"], off=ex["off"], platform=ex.get("platform"), geometry=ex.get("geometry"))
    return out


def _downsample(a, cap):
    import numpy as np
    sx = max(1, int(np.ceil(a.shape[0] / cap[0])))
    sy = max(1, int(np.ceil(a.shape[1] / cap[1])))
    return a[::sx, ::sy], sx, sy


def _mode_map(m, rects, window, label, extra):
    """|E|^2 = e_t^2 + e_z^2 (max 1) on a capped grid, with the painted rectangles clipped to the window (nm)."""
    import numpy as np
    I = m.e_t ** 2 + m.e_z ** 2
    I = I / float(I.max())
    Id, sx, sy = _downsample(I, MODE_MAP_MAX)
    x0, x1, y0, y1 = window
    outl = []
    for r in rects:
        a0, a1, b0, b1 = max(r.x0, x0), min(r.x1, x1), max(r.y0, y0), min(r.y1, y1)
        if a1 > a0 and b1 > b0:
            outl.append({"name": r.name, "material": str(r.material), "x0": a0, "x1": a1, "y0": b0, "y1": b1})
    return {"label": label, "x_nm": [float(v) for v in m.grid.x[::sx]], "y_nm": [float(v) for v in m.grid.y[::sy]],
            "I": [[round(float(v), 4) for v in row] for row in np.asarray(Id).T],      # rows = y, columns = x (Plotly z)
            "grid_nm": [float(m.grid.dx), float(m.grid.dy)], "shown_every": [sx, sy], "outlines": outl,
            "window_nm": [float(v) for v in window], "n_eff": float(m.n_eff), **extra}


def mode_profile_job(spec):
    """|E|^2 maps of the III-V-on-chip section (where the dot emits) and of the chip section (where the photon travels),
    from fsim_core.modesolver.solve through the cached hybrid_wg solves, with the section numbers of the chain."""
    from fsim_core import hybrid_wg
    from fsim_core.compose import structures as st
    sent, sv, leaves, em, T_K, lam = _hybrid_parts(spec)
    why = st.hybrid_waveguide_incompatibility(em, {"beam_material": sv["beam_material"]}, T_K)
    if why:
        return {"kind": HYBRID_KIND, "incompatible": why}
    try:                                  # a geometry with no guided mode is a named reason, as in the structure response
        chip, beam, pol, res = st.hybrid_waveguide_geometry(st._V(sent, sv))
        res_eff = res or hybrid_wg.default_res(lam)
        # the chain's window (hybrid_wg.chain -> fit_margins): the maps and n_eff are those of the solves the chain uses
        chip = hybrid_wg.fit_margins(chip, beam, lam, pol, res_eff)[0]
        dip = (1.0, 0.0, 0.0) if pol == "TE" else (0.0, 1.0, 0.0)
        s3 = hybrid_wg.iiiv_section_mode(chip, beam, lam, pol, res, dip, n_host=em.n_host)
        sc = hybrid_wg.chip_section_mode(chip, beam, lam, pol, res)
        m3, _ = hybrid_wg._fund(chip, beam, lam, pol, res_eff, True)
        mc, _ = hybrid_wg._fund(chip, beam, lam, pol, res_eff, False)
    except ValueError as err:
        return {"kind": HYBRID_KIND, "incompatible": f"the mode solve failed: {err}"}
    sec3 = hybrid_wg.section(chip, beam, lam, True)
    secc = hybrid_wg.section(chip, beam, lam, False)
    tag = _widest([leaves[k].tag for k in _HWG_GEOM_KEYS if k in leaves])
    fin = lambda x: None if x is None or not math.isfinite(float(x)) else float(x)   # noqa: E731
    beam_map = _mode_map(m3, sec3.rects, sec3.window, "III-V beam on the chip (the dot emits here)", {
        "n_g": fin(s3["n_g"]), "n_g_material_dispersive": fin(s3["n_g_material_dispersive"]), "A_eff_um2": fin(s3["A_eff_um2"]),
        "beam_fraction": fin(s3["beam_fraction"]), "mode_count": int(s3["mode_count"]), "dot_xy_nm": list(s3["dot_xy_nm"])})
    chip_map = _mode_map(mc, secc.rects, secc.window, "chip guide (the photon travels here)", {
        "n_g": fin(sc["n_g"]), "n_g_frozen": fin(sc["n_g_frozen"]), "Gamma_LN_E2": fin(sc["Gamma_LN_E2"]),
        "Gamma_LN_EO": fin(sc["Gamma_LN_EO"]), "mode_count": int(sc["mode_count"]),
        "mode_count_capped": bool(sc["mode_count_capped"]), "n_LN_seen": fin(sc["n_LN_seen"])})
    return {"kind": HYBRID_KIND, "lambda_nm": lam, "pol": pol, "res_nm": float(res_eff), "tag": tag,
            "source": "semi-vectorial finite-difference mode solve (Stern, IEE Proc. J 135, 56 (1988)) of the entered geometry",
            "sections": {"beam": beam_map, "chip": chip_map},
            "hybridisation_warning": sc.get("hybridisation_warning")}


def _model_series(paper, spec) -> list:
    """The engine's model curve for every paper series entry (central point of every other leaf)."""
    from fsim_core.compose import engine
    out = []
    for s in _pget(paper, "series", []) or []:
        sid = s.get("id") if isinstance(s, dict) else None
        try:
            xpath = s["x"]["path"]
            yobs = s["y"]["observable"]
            conv = s["y"].get("convention")
            req = f"{yobs}:{conv}" if conv else yobs
            xs = [float(p[0]) for p in s.get("points", [])]
            if not xs:
                out.append({"id": sid, "error": "series has no x points"})
                continue
            res = engine.series(spec, xpath, xs, [req])
            out.append({"id": sid, "path": xpath, "request": req, "x": res["x"], "y": res["y"][req],
                        "tag": res["tag"][req], "unit": res.get("unit"), "failed": res["failed"],
                        "note": "model at the central value of every other leaf"})
        except Exception as exc:  # noqa: BLE001 -- one bad series must not lose the report
            out.append({"id": sid, "error": f"{type(exc).__name__}: {exc}"})
    return out


def reproduce_job(paper_id, card_sha256=None, papers_dir=None):
    import dataclasses
    from pathlib import Path
    papers = _need_papers()
    path = (Path(papers_dir) if papers_dir else PAPERS_DIR) / _card_path(paper_id).name
    if card_sha256 is not None and _card_sha(path) != card_sha256:
        raise ValueError(f"card {paper_id!r} changed since the job was submitted")
    paper = papers.load_paper(path)
    report = papers.reproduce(paper)
    if dataclasses.is_dataclass(report) and not isinstance(report, type):
        rep = dataclasses.asdict(report)
    elif hasattr(report, "to_dict"):
        rep = report.to_dict()
    else:
        rep = report
    items = rep.get("items") if isinstance(rep, dict) else None
    if items:
        by_id = {e.get("item"): e for e in paper.reproduce if e.get("mode")}
        for it in items:
            e = by_id.get(it.get("id"))
            if e is not None:
                try:
                    it["argmax_full"] = _argmax_full(paper, e)
                except Exception:  # noqa: BLE001 -- the display argmax is still there
                    it["argmax_full"] = None
    return {"paper": paper_id, "card_sha256": _card_sha(path), "report": rep,
            "items": items,
            "model_series": _model_series(paper, _pget(paper, "device"))}


# ------------------------------------------------------------------ routes
def register(app):
    from flask import Response, request

    from .jobs import UnsupportedRun
    from .serialize import dumps

    def _out(obj, status=200):
        return Response(dumps(obj), status=status, mimetype="application/json")

    @app.errorhandler(ComposeError)
    def _compose_error(exc):
        return _out({"error": exc.message, **exc.extra}, exc.status)

    def jm():
        return app.config["JOB_MANAGER"]

    def _body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ComposeError("request body must be a JSON object")
        return data

    def _submit(fn, kwargs, eta, label):
        try:
            return jm().submit_call(fn, kwargs, eta, label=label)
        except ValueError as exc:
            raise ComposeError(str(exc)) from exc

    # ---------------------------------------------------------------- composer
    @app.get("/api/compose/registry")
    def compose_registry():
        return _out(registry_payload_cached())

    @app.post("/api/compose/validate")
    def compose_validate():
        body = _body()
        if "spec" not in body:
            raise ComposeError("body must carry spec")
        return _out(validate_payload(body["spec"]))

    @app.post("/api/compose/run")
    def compose_run():
        from .api_cards import design_from_dict
        body = _body()
        spec, _res = _valid_spec(body)
        mode = body.get("mode", "point")
        if mode not in ("point", "tsweep"):
            raise ComposeError("mode must be point or tsweep")
        run_body = {"mode": "point"}
        if mode == "tsweep":
            grid = body.get("T_grid")
            if grid is None:
                raise ComposeError("tsweep needs T_grid: [T, ...] or {lo, hi, n}")
            n = grid.get("n") if isinstance(grid, dict) else (len(grid) if isinstance(grid, list) else None)
            if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_TSWEEP_POINTS:
                raise ComposeError(f"tsweep T_grid must carry 1..{MAX_TSWEEP_POINTS} points")
            run_body["T_grid"] = grid
        name = body.get("name") or "composed"
        design = design_from_dict({"name": name, "platform": "composed", "composed": spec})
        try:
            resp = jm().submit_run(run_body, design, name)
        except UnsupportedRun as exc:
            return _out({"error": str(exc), **exc.payload}, 400)
        except (ValueError, KeyError, TypeError) as exc:
            raise ComposeError(str(exc)) from exc
        return _out(resp)

    @app.post("/api/compose/series")
    def compose_series():
        body = _body()
        spec, res = _valid_spec(body)
        path = body.get("path")
        if not isinstance(path, str) or path not in res["resolved"]:
            raise ComposeError(f"path must be one of the spec's leaf paths: {sorted(res['resolved'])}")
        values = body.get("values")
        if (not isinstance(values, list) or not 1 <= len(values) <= MAX_SERIES_POINTS
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in values)):
            raise ComposeError(f"values must be a list of 1..{MAX_SERIES_POINTS} finite numbers")
        observables = _check_observables(body.get("observables"))
        resp = _submit(SERIES_FN, {"spec": spec, "path": path, "values": [float(v) for v in values],
                                   "observables": observables}, series_eta(spec, len(values)), "series")
        return _out(resp, 200 if resp.get("cached") else 202)

    @app.post("/api/compose/pulse-end")
    def compose_pulse_end():
        from fsim_core.compose import optimum
        body = _body()
        spec, _res = _valid_spec(body)
        ph, ra = body.get("phonons", True), body.get("radiative", True)
        if not isinstance(ph, bool) or not isinstance(ra, bool):
            raise ComposeError("phonons and radiative must be true or false")
        try:
            optimum.pulse_end_check(spec, ph)
        except ValueError as exc:
            raise ComposeError(str(exc), 422) from exc
        resp = _submit(PULSE_END_FN, {"spec": spec, "phonons": ph, "radiative": ra}, 3.0, "pulse-end")
        return _out(resp, 200 if resp.get("cached") else 202)

    def _scene(spec, display):
        try:
            mod = importlib.import_module("fsim_studio.scene_compose")
        except ModuleNotFoundError as exc:
            if exc.name == "fsim_studio.scene_compose":
                raise ComposeError("fsim_studio.scene_compose is not available yet", 501) from exc
            raise
        if not isinstance(spec, dict):
            raise ComposeError("spec must be a composed spec object")
        if display is not None and not isinstance(display, dict):
            raise ComposeError("display must be an object")
        if not (display or {}).get("display_as"):
            hint = display_hint(spec)                 # R2-3D: a paper card's illustrative geometry for a lumped structure
            if hint:
                display = {**(display or {}), **hint}
        return _out(mod.describe(spec, display))

    @app.get("/api/compose/scene")
    def compose_scene_get():
        raw = request.args.get("spec")
        if not raw:
            raise ComposeError("spec query parameter (JSON) is required")
        try:
            spec = json.loads(raw)
            raw_display = request.args.get("display")
            display = json.loads(raw_display) if raw_display else None
        except ValueError as exc:
            raise ComposeError("spec and display must be JSON") from exc
        return _scene(spec, display)

    @app.post("/api/compose/scene")
    def compose_scene_post():
        body = _body()
        return _scene(body.get("spec"), body.get("display"))

    def _hybrid_submit(fn, label, eta):
        body = _body()
        spec, _res = _valid_spec(body)
        if (spec.get("structure") or {}).get("kind") != HYBRID_KIND:
            raise ComposeError(f"this view needs the {HYBRID_KIND} structure", 422)
        resp = _submit(fn, {"spec": spec}, eta, label)
        return _out(resp, 200 if resp.get("cached") else 202)

    @app.post("/api/compose/hybrid")
    def compose_hybrid():
        return _hybrid_submit(HYBRID_FN, "hybrid", 6.0)

    @app.post("/api/compose/mode_profile")
    def compose_mode_profile():
        return _hybrid_submit(MODE_PROFILE_FN, "mode-profile", 6.0)

    @app.get("/api/compose/examples")
    def compose_examples():
        return _out(list_examples())

    @app.get("/api/compose/tier/fock")
    def compose_tier_fock():
        return _out(fock_design())

    @app.put("/api/compose/saved-run/<name>")
    def compose_saved_run_put(name):
        return _out(put_saved_run(name, _body()))

    @app.get("/api/compose/saved-run/<name>")
    def compose_saved_run_get(name):
        return _out(get_saved_run(name))

    # ---------------------------------------------------------------- papers
    @app.get("/api/papers")
    def papers_list():
        papers = _need_papers()
        out = []
        for p in papers.list_papers(str(PAPERS_DIR)):
            pid = (_pget(p, "meta", {}) or {}).get("id")
            if not pid:
                continue
            try:
                out.append(paper_summary(p, _card_path(pid)))
            except ComposeError:
                continue
        return _out(out)

    @app.get("/api/papers/<paper_id>")
    def paper_get(paper_id):
        from fsim_core.compose import validate_spec
        paper, path = _load_paper(paper_id)
        device = _pget(paper, "device", {})
        return _out({**paper_summary(paper, path), "meta": _pget(paper, "meta"), "device": device,
                     "resolved": validate_spec(device)["resolved"], "reported": _pget(paper, "reported", []),
                     "series": _pget(paper, "series", []), "reproduce": _pget(paper, "reproduce", []),
                     "fits": _pget(paper, "fits", []),
                     "inputs_from_paper": sorted(_pget(paper, "inputs_from_paper", []) or []),
                     "card_sha256": _card_sha(path)})

    @app.post("/api/papers/<paper_id>/reproduce")
    def paper_reproduce(paper_id):
        _paper, path = _load_paper(paper_id)
        resp = _submit(REPRODUCE_FN, _reproduce_kwargs(paper_id, path), 5.0, f"paper-{paper_id}")
        return _out(resp, 200 if resp.get("cached") else 202)

    @app.get("/api/papers/<paper_id>/design")
    def paper_design(paper_id):
        paper, _path = _load_paper(paper_id)
        return _out(central_design(paper_id, _pget(paper, "device")))

    @app.post("/api/papers/<paper_id>/design")
    def paper_design_optimum(paper_id):
        paper, _path = _load_paper(paper_id)
        body = _body()
        entry = next((e for e in _pget(paper, "reproduce", []) or [] if e.get("item") == body.get("item") and e.get("mode")), None)
        if entry is None:
            raise ComposeError("item must name an optimum / at_optimum ledger item of this card", 400)
        src = _optimum_source(paper, entry)
        argmax = body.get("argmax_full")
        if src is None:
            raise ComposeError("item has no optimum behind it", 400)
        if argmax is None:                      # an older cached reproduce result carries no unrounded argmax: search again
            from fsim_core.compose import optimum as _opt
            res = _opt.optimise(paper.device, src["optimum"])
            argmax = _leaf_values(res["values"], src)
        if not isinstance(argmax, dict) or not argmax:
            raise ComposeError("argmax_full must be an object of leaf values", 400)
        extra = sorted(set(argmax) - set(_optimum_leaf_paths(src)))
        if extra:
            raise ComposeError(f"argmax_full carries leaves the optimum does not move: {extra}", 400)
        return _out({**optimum_design(paper_id, _pget(paper, "device"), argmax, src), "item": entry["item"]})


__all__ = ["register", "ComposeError", "display_hint", "series_job", "reproduce_job", "validate_payload",
           "pulse_end_job", "registry_payload_cached", "central_design", "list_examples", "fock_design"]
