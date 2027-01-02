# qd-photon-sim

A Python simulator for electrically driven epitaxial quantum-dot (QD)
single-photon sources. It computes the second-order correlation at zero delay,
g2(0), the brightness (collected photon flux), and how both change with
temperature, and it provides an inverse-design mode that turns a g2(0) target
into required device parameters.

The core is headless numpy/scipy code. Three front ends sit on top of it:
a local web application (FSIM Studio), a Dear PyGui device designer, and a
Streamlit dashboard. None of the front ends contains physics.

## What it models

- **Statistics of the source.** Exciton-biexciton cascade emission with
  Lorentzian lineshapes and spectral filtering, injection background, and the
  resulting g2(0) and brightness as functions of temperature and drive.
- **Three levels of dynamics.**
  - Rate equations (the default, fast path).
  - A hand-written Lindblad master-equation core (`fsim_core/lindblad.py`)
    for density-matrix calculations.
  - Independent-boson-model (polaron) phonon lineshapes with a dot-geometry
    form factor (`fsim_core/qd_gf.py`).
- **Device tiers.**
  - Edge-emitting InP-dot devices at elevated temperature (ridge waveguide,
    p-i-n transport, confinement levels, CW correlation).
  - A planar nitride (InGaN/GaN) cavity tier, including polar and nonpolar
    orientation and the quantum-confined Stark shift.
  - A nitride nanowire tier (vertical and horizontal geometries, injector and
    surface models).
  - A resonantly driven Fock-state source tier (`fsim_core/resonant_source.py`)
    built on the Lindblad core.
  - A dot on a chip: GaAs and InP dots coupled to SiN, thin-film LiNbO3 and
    LiNbO3-on-SiN waveguides (`fsim_core/hybrid_wg.py`).
- **Electrical sources that release one carrier per clock cycle.** Three
  drives of the Composer: an electron-hole turnstile, an InGaAsP/InP dot that
  receives one electron per cycle, and an InAs/InAlAs dot that receives one
  hole per cycle. The photon is stored in a closed cavity and let out by an
  electrical output. The gate can be perfect or real (voltage edges, early
  hops, loading; `fsim_core/gate_clock.py`). These are calculations for
  devices nobody has made.
- **Source test for boson sampling.** The Composer compares photons per cycle,
  overlap and g2(0) with what 2 to 5 photons at once need on an 8-channel chip.
  The repository models the source only, not the chip.
- **Thermal and cavity layers.** A spreading-resistance thermal stack with
  junction temperature and runaway detection, and cavity tracking, Purcell
  enhancement and collection gain.
- **Inverse design.** `fsim_core/spec.py` converts a g2(0) target into the
  required linewidth, gain, mode volume and background budget. It produces
  necessary conditions, not a cavity geometry.

Scope limit: no growth modelling.

## Provenance discipline

Every parameter in a card carries one of four tags:

| Tag | Meaning |
|---|---|
| `[V]` | Verified against the cited paper |
| `[DR]` | Derived from published data, or calculated; the source text says when the calculation is not in this repository |
| `[E]` | Estimate or class range |
| `[A]` | Assumption |

Every output inherits the **widest** (least certain) tag found anywhere in its
input chain, and the card schema enforces this. Ranges are swept, never
averaged. Inputs tagged `[A]` can be evaluated as envelopes (bands and
sensitivity rankings) instead of point predictions. Literature numbers in the
code are cited by author, journal and year.

## Validation classes

Each check in `verify/` belongs to exactly one of five classes. Keeping them
apart avoids presenting a calibration as if it were a prediction.

| Class | Meaning |
|---|---|
| Numerical verification | One method checked against another (for example a closed form against Monte Carlo) under the same physical assumptions; no external data. |
| Source transcription | A number, formula or claim in the code checked against the paper that states it, or a structural check of the evidence ledger. |
| Calibration | Free parameters fitted to data and evaluated on that same data. Not held-out validation. |
| Unfitted comparison | A previously fixed model or class range compared with published data it was not fitted to, with no parameter adjusted. Still not held-out, because the target was known when the ranges were chosen. |
| Held-out prediction | A model checked against data withheld from fitting and range selection. |

Published datasets used for calibration or comparison are cited by reference
only: Chatzarakis et al., Phys. Rev. Applied 20, 034011 (2023); Laferriere
et al., Nano Lett. 23, 962 (2023); Reischle et al., Appl. Phys. Lett. 97,
143513 (2010) and Opt. Express 16, 12771 (2008); Zhao et al. (laser model);
Deshpande et al. (2014, nitride comparison).

Two points about the data:

- The comparisons run against digitizations of published figures plus values
  printed in the papers, not author-released datasets. The source PDFs are not
  distributed, so reproducing a fit from scratch means obtaining the papers and
  re-extracting the data.
- The rule that an anchor claim rest on two independently verified sources is
  a policy for this repository's evidence ledger, not a general scientific
  requirement.

## Validation record

The same five classes applied to every script in `verify/`; each script is
named exactly once. Where a script also carries a few checks of another class,
its main class is listed here and the exception is stated in its docstring.

- **(N) numerical verification** — one method checked against another, or
  against closed forms and bit-for-bit against the module it wraps, with no
  external data: `earlier_e14.py`, `earlier_shear.py`, `gate_d1.py`, `gate_d2.py`, `gate_d3.py`, `gate_spec.py`, `gate_v11_gui.py`, `run_all.py`, `verify4.py`, `verify_compose_drives.py`, `verify_compose_electrical.py`, `verify_compose_engine.py`, `verify_compose_equivalence.py`, `verify_compose_hom_pumped.py`, `verify_compose_ladder.py`, `verify_compose_materials.py`, `verify_compose_matrix.py`, `verify_compose_onehole.py`, `verify_compose_oneway.py`, `verify_compose_polaron.py`, `verify_compose_spec.py`, `verify_compose_structures.py`, `verify_compose_turnstile.py`, `verify_cw_g2.py`, `verify_dbr.py`, `verify_designer_rt.py`, `verify_deterministic_cycle_counting.py`, `verify_device_rt.py`, `verify_disk_levels.py`, `verify_dot_levels.py`, `verify_drive.py`, `verify_fsim.py`, `verify_gate_clock.py`, `verify_gf.py`, `verify_hole_layer.py`, `verify_hybrid_waveguide.py`, `verify_inas_barriers.py`, `verify_ingaasp_inp.py`, `verify_injector_reservoir.py`, `verify_injector_vectorized.py`, `verify_island_strain.py`, `verify_lindblad.py`, `verify_line_release.py`, `verify_loading.py`, `verify_mirror_output.py`, `verify_nitride_cavity.py`, `verify_nitride_device.py`, `verify_nitride_geometry.py`, `verify_nitride_geometry_device.py`, `verify_nitride_geometry_sweep.py`, `verify_nitride_levels.py`, `verify_nitride_nanowire_device.py`, `verify_nitride_nanowire_injector.py`, `verify_nitride_nanowire_levels.py`, `verify_nitride_nanowire_photonics.py`, `verify_nitride_nanowire_surface.py`, `verify_nitride_nanowire_sweep.py`, `verify_nitride_nanowire_transport.py`, `verify_nitride_orientation.py`, `verify_nitride_stark.py`, `verify_nitride_sweep.py`, `verify_nitride_transport.py`, `verify_nitride_turnstile.py`, `verify_nitride_z_profile.py`, `verify_onehole_source.py`, `verify_oneway_cavity.py`, `verify_oneway_source.py`, `verify_pair_alignment.py`, `verify_param_tex.py`, `verify_phc_fdir.py`, `verify_presentation.py`, `verify_presentation2.py`, `verify_pulse_counting.py`, `verify_resonant_source.py`, `verify_rt_edge_sweep.py`, `verify_scene_compose.py`, `verify_scene_support.py`, `verify_sde.py`, `verify_source_criteria.py`, `verify_spec_rt.py`, `verify_studio_api.py`, `verify_studio_compose.py`, `verify_studio_explain.py`, `verify_studio_explore_a.py`, `verify_studio_explore_b.py`, `verify_studio_library.py`, `verify_studio_support.py`, `verify_swept_cavity.py`, `verify_theme.py`, `verify_turnstile.py`, `verify_waveguide.py`, `verify_zhao_spectrum.py`.
- **(T) source transcription** — numbers, formulas or ledger structure checked
  against the paper or the contract that states them:
  `audit_physics.py` (transcription of the physics constants and formulas against the papers);
  `verify_card_loader.py` (literature card loader against the legacy loader and card contents);
  `verify_card_provenance.py` (every card number and quoted source statement searched verbatim in the paper texts on disk; the NOT_FOUND report is informational, the gate is its planted-error `--self-test`);
  `verify_citations.py` (offline check of both citation ledgers);
  `verify_comsol_anchors.py` (COMSOL anchor intake harness (file set, schema and units of delivered folders));
  `verify_materials.py` (material parameters against the cited papers);
  `verify_nitride_materials.py` (nitride material parameters against the cited papers);
  `verify_nitride_cards.py` (nitride literature cards against the contract and ledger);
  `verify_nitride_geometry_cards.py` (nitride geometry cards against the contract and ledger);
  `verify_nitride_nanowire_cards.py` (nanowire cards against the contract and ledger);
  `verify_nitride_nanowire_contract.py` (nanowire contract document against the live modules and specs);
  `verify_rt_edge_cards.py` (rt-edge design cards against the contract and ledger);
  `verify_rt_edge_contract.py` (evidence-ledger structure validator (schema, sources, headings, this record));
  `verify_rt_edge_papers.py` (rt-edge anchors against the source papers);
  `verify_transport.py` (transport formulas against closed forms and cited values).
- **(C) parameter calibration** — free parameters fitted to data and evaluated
  on that same data, not held-out validation:
  `_phase0_fit.py` (clone-safe recomputation of the V-a joint fit used by the verifiers);
  `verify_ibm_bundle.py` (opt-in IBM-calibrated V-a fit bundle, evaluated on the data it was fit to);
  `verify_reproduce_cards.py` (production model against the expectation ledger of published measurements (calibration, unfitted and held-out rows are labelled in the ledger)).
- **(M) model-vs-data comparison, unfitted** — a previously fixed model checked
  against published data it was not fitted to:
  `verify_paper_devices.py` (paper-device gate, composed engine at each paper's device against the expectation ledger).
- **(P) held-out prediction** — currently empty: no check is made against data
  withheld from fitting and range selection.

## Installation

```
pip install -r requirements.txt
```

Requires Python 3.9 or newer. Dependencies: numpy, scipy, matplotlib, PyYAML,
streamlit, plotly, dearpygui. Node.js is needed only for the browser-based
verifiers (`verify/*.cjs`); everything else runs without it.

## Running

### FSIM Studio

A local web application over `fsim_core`. The server binds to 127.0.0.1 only.

```
run-studio.bat                 # Windows; native window
run-studio.bat --browser       # default browser instead
./run-studio.sh                # POSIX equivalent

python -m fsim_studio [--browser] [--no-window] [--port N]
```

Workspaces:

- **Overview**: landing page summarising each stored sweep campaign under
  `out/` (verdict line, counts, generated figures and CSVs).
- **Designer**: edit a device (dot, cavity, drive, injection, thermal stack),
  validate it, and run it, with optional envelope mode for ranged inputs.
- **Compare**: place several runs side by side and export a comparison report.
- **Results**: browse stored sweep campaigns under `out/`, with filtering and
  tables.
- **Explain**: step-by-step breakdowns of how a result was computed, plus model
  explorers for the filtered cascade and drive statistics, phonon lineshapes,
  transport and nitride Stark shift, and the QD laser model.
- **Library**: literature parameter cards with their tags and published-data
  overlays.
- **Story**: scripted, scene-based walkthroughs, including 3D device scenes.

The HTTP API is documented in `fsim_studio/API.md`.

### Legacy front ends

```
python fsim_gui/designer.py        # Dear PyGui device designer
streamlit run fsim_gui/app.py      # Streamlit validation dashboard
```

The designer provides a block-diagram device chain, a fabrication-stack editor
with a live cross-section, envelope mode, A/B/C comparison slots and report
bundles. Launchers are `run-designer.bat|sh` and `run-dashboard.bat|sh`.

### Scripts

`scripts/` holds batch drivers that write figures and CSVs under `out/`, for
example `run_phase0.py` to `run_phase3.py` (validation fits, thermal maps,
requirement envelopes), `run_spec.py` (inverse-design spec sheets),
`run_rt_edge.py` (edge-emitter sweep), `run_nitride_cavity.py`,
`run_nitride_nanowire.py` and `run_fock_source.py`.

## Verification

```
python verify/verify_fsim.py && python verify/audit_physics.py && python verify/verify_materials.py && python verify/verify_cw_g2.py && python verify/verify_dot_levels.py && python verify/verify_waveguide.py && python verify/verify_transport.py
```

Each script exits 0 only if all of its checks pass. `verify/` also contains
per-module suites for the Lindblad core, the nitride and nanowire tiers, the
resonant source, and Studio (`verify_studio_*.py` and the `.cjs` browser
verifiers). Modules with independent Monte Carlo or finite-difference second
methods are checked against them. `tests/oracles/` holds independent
electromagnetic reference formulas used only as test oracles; they are never
imported by the library.

## Repository layout

| Path | Contents |
|---|---|
| `fsim_core/` | Headless physics and assembly: parameter-card schema (`card.py`), spectral filtering, drive statistics, thermal stack, cavity, `device.py` (design blocks, `evaluate()`, `evaluate_envelope()`), `spec.py` (inverse design), `lindblad.py`, `qd_gf.py`, `resonant_source.py`, and the edge-emitter and nitride tier modules |
| `fsim_studio/` | FSIM Studio server, job and cache handling, and web front end (`web/`); API reference in `API.md` |
| `fsim_gui/` | Dear PyGui designer (`designer.py`) and Streamlit dashboard (`app.py`) |
| `fsim_viz/` | Matplotlib figure factory; each figure ships with its CSV |
| `fsim_theme/` | Shared design tokens, plot styles and fonts for all front ends |
| `cards/` | Parameter cards for published datasets and `*-design.yaml` device designs |
| `scripts/` | Batch drivers for sweeps, fits and spec sheets |
| `verify/` | Regression suites, physics audit against published values, and evidence-ledger data |
| `tests/oracles/` | Independent reference implementations used only by tests |
| `skills/` | Citation-verification helpers (see `THIRD_PARTY.md`) |
| `data/` | Small input tables |
| `out/` | Generated report bundles (figures and CSVs), regenerable from `scripts/` |

## License

MIT; see `LICENSE`. The files under `skills/` are adapted from third-party
code under a different license; see `THIRD_PARTY.md`.
