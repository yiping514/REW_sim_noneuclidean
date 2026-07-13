# psm_fast

A JAX/GPU rewrite of the PSM2025 C++ thin-shell forming solver (van Rees discrete Cosserat shell), plus
English-wheel multi-pass forming and differentiable inverse design. It reproduces the C++ reference to
**0.06% Procrustes** and runs **up to ~10× faster** at dataset-scale meshes, on the same hardware.

The solver minimizes the two-layer DCS elastic energy `E(V, φ)` over vertex positions `V` and free
edge-director DOFs `φ`, taking a bilayer rest metric (the prescribed growth / plastic eigenstrain) to its
equilibrium shape. Same physics as the C++ `bilayer_growth` sim; the difference is the substrate (on-device
JAX L-BFGS) and the algorithm (coarse→fine continuation).

It also takes the C++'s **zigzag toolpath input natively** — `(N, lv, α, w, rotation, gtop, …)` → shape, with
**no C++ run**: the C++ `ZigZagGrowth.hpp` zigzag→growth mapping is ported to JAX (`zigzag_growth.py`,
validated to the C++ `init_aform` at machine precision; `run_zigzag.py` is the end-to-end driver).

## Status

| Capability | State |
|---|---|
| Forward equilibrium solve (vs C++ reference) | **validated**, 0.06% Procrustes on the zigzag, from flat |
| Native zigzag growth (params → a-form, no C++) | **validated** — matches C++ `init_aform` to 5e-16 (`zigzag_growth.py`); params→shape end-to-end 0.023% Procrustes vs C++ (`run_zigzag.py`) |
| Speed vs C++ HLBFGS (same server) | **0.9× at 3k verts → 4.4× at 12.6k → 10.1× at 25k** (continuation; gain grows with mesh) |
| Goal-2: incremental multi-pass English-wheel forming | **validated**, 5/5 tests (`validate_goal2.py`) |
| Goal-3: differentiable inverse design | demonstrated (1 parameter, FD slope); scalable adjoint blocked by the soft-φ near-null space |
| Goal-1: true 10× (mesh-independent) | diagnosed (`S0_thinshell_diagnosis.md`); buckling-continuation numerics, deferred |
| φ-elimination (static condensation) | de-risk **in progress** — see Caveats |

## Layout

**Self-contained** — everything needed is in this directory; no dependency on `PSM2025/` or `compare/`. The
core that used to be imported from `psm_jax2`/`compare` is **vendored** here, so you can copy `psm_fast/`
anywhere and run it.

```
psm_fast/
├── dcs_bilayer_energy.py, dcs_bilayer.py   ← the validated DCS energy (psm_fast's own)
├── continuation.py, multipass_forming.py, goal3_inverse.py, validate_goal2.py, …  ← the pipeline
├── ondevice_lbfgs.py        ← vendored: the on-device GPU L-BFGS
├── _cpp_io.py               ← vendored: reader for the C++ .dat exports
├── psm_jax2/                ← vendored subset (geometry, mesh, operators, dcs_bending,
│                               plasticity, english_wheel) + a minimal __init__
└── cpp_run_zz/, cpp_run_zz_full/, cpp_run_strip/   ← C++ reference data (a case each)
```

The vendored `psm_jax2/` is a frozen copy of the upstream subset (source: `PSM2025/psm_jax2/`); `solver.py`
and `viz.py` are intentionally not vendored. The scripts put `psm_fast/` first on `sys.path`, so these
vendored copies are always used even if an upstream `PSM2025/psm_jax2` also exists nearby. To re-sync after an
upstream change, re-copy those six modules.

### Core
- **`dcs_bilayer_energy.py`** — the validated two-layer DCS energy. `total_energy_VPhi(V, φ, F, edges, fe,
  signs, va, vb, a_bot, a_top, bform, Y, nu, t)` = per-face stretching + bending + mixed coupling over the
  two layers, with the free edge-director scalar DOFs φ. This is *the* forward model; everything else feeds it.
- **`dcs_bilayer.py`** — companion geometry/topology helpers for the energy.
- The minimizer is `ondevice_lbfgs.py` (vendored): `build_lbfgs(E, value_and_grad, m)` and
  `build_lbfgs_param(...)` — an on-device (GPU-resident) L-BFGS with backtracking-Armijo line search, so the
  whole solve stays on the device (no per-iteration host round-trip).

### Forward solve / speed
- **`continuation.py`** — coarse→fine continuation: solve a coarse mesh from flat, prolongate as the warm
  start for the fine mesh. Breaks the mesh-dependent L-BFGS iteration count; the source of the speedup.
- **`bench_ewzigzag.sh`** (server) + **`bench_ewzigzag_viz.py`** — the C++-vs-psm_fast speed benchmark.
- **`newton_minres.py`**, **`stage0_*.py`** — goal-1 diagnosis (the thin-shell κ≈1/t² conditioning, the
  Newton-MINRES inner solve, the buckling-amplitude continuation cost). Writeup: `S0_thinshell_diagnosis.md`.

### Native zigzag growth (params in, no C++)
- **`zigzag_growth.py`** — JAX/numpy port of the C++ `ZigZagGrowth.hpp` (`buildZigZagStrips` + `apply`) and
  `GrowthHelper::computeAbarsOrthoGrowth`, plus the bilayer wiring. `zigzag_aforms(V, F, N=…, lv_mm=…,
  alpha_deg=…, w_mm=…, rotation_deg=…, gtop=…, gbot=…, ortho=…, offset_*_mm=…, profile_mode=…, psm_basis=True)`
  → per-layer rest metrics `(a_bot, a_top)`, identical to the C++ `-growth_type zigzag` `init_aform`. So
  psm_fast takes the zigzag toolpath params directly.
- **`run_zigzag.py`** — standalone driver: zigzag params (+ procedural or loaded mesh) → native growth → solve
  → formed shape. `--data DIR` reuses a C++ run's mesh and reports Procrustes vs its `final_Xc`.
- **`validate_zigzag_port.py`** — face-by-face check of the port vs the C++ `init_aform` (matched to 5e-16).

### Goal-2: incremental multi-pass forming
- **`multipass_forming.py`** — each English-wheel pass deposits a per-face plastic increment along a
  surface-following toolpath (`psm_jax2.english_wheel`), composes the plastic state multiplicatively
  (`psm_jax2.plasticity`), derives the two per-layer SPD rest metrics, and re-equilibrates the validated
  energy warm-started from the previous shape (non-flat start + springback). → `multipass_out/`.
- **`multipass_viz.py`** — progressive-shape + amplitude/curvature figure.
- **`validate_goal2.py`** — 5-test validation suite (`validate_viz.py` makes the figure):
  T1 per-pass convergence integrity, T2 strain→curvature vs the exact rest curvature, T3 pullback
  frame-indifference + stretch-handling + `det(F_p)` volume drift, T4 multiplicative composition,
  T5 mesh-aliasing (uniform + localized band). → `validate_out/report.json`, `validate_goal2.png`.

### Goal-3: inverse design
- **`goal3_inverse.py`** — tune a pass parameter to hit a target formed shape. The forward model is
  end-to-end differentiable; the 1-parameter case uses an FD slope (the scalable implicit-function-theorem
  adjoint is blocked by the soft-φ subspace — see Caveats).

### Dev / validation helpers
`fit_phi*.py`, `validate_secondff*.py`, `validate_phic.py`, `p1_gate*.py`, `solve_vphi.py`,
`run_diagnostic.py`, `phi_elim_derisk.py` — energy/secondFF/φ checks and the φ-elimination de-risk.

## Install / run

```bash
# JAX: local CPU is fine for small meshes; the server venv has jax[cuda12] on the Blackwell GPUs.
export JAX_ENABLE_X64=1            # the scripts set this themselves; fp64 by default

# forward solve + speed (coarse→fine continuation), prints wall-time + Procrustes vs the C++ shape
python continuation.py --coarse cpp_run_zz --fine cpp_run_zz_full

# zigzag forming from params, fully native (no C++): params → growth → solve → shape
python run_zigzag.py --lx 0.13 --ly 0.16 --nx 80 --N 10 --lv_mm 140 --alpha_deg 9.13 --w_mm 10 --gtop 0.003
#   …or reuse a C++ run's mesh and check the shape matches:
python run_zigzag.py --data cpp_run_zz --N 10 --lv_mm 140 --alpha_deg 9.13 --w_mm 10 --gtop 0.003 \
       --offset_dy_mm 30 --profile_mode center_peak --top_end_ratio 0.4 --top_profile_power 2.0
# validate the zigzag port vs the C++ init_aform (needs a run dir with argumentparser.log)
python validate_zigzag_port.py --data cpp_run_zz

# goal-2 multi-pass forming
python multipass_forming.py --L 0.1 --nx 40 --npasses 6
python multipass_viz.py

# goal-2 validation (use --quick for a tiny smoke test)
python validate_goal2.py --nx 40
python validate_viz.py

# goal-3 inverse design
python goal3_inverse.py --target 5.0

# goal-1 spectrum diagnosis (run on 2 mesh sizes for the scaling)
python stage0_spectrum.py --data cpp_run_zz cpp_run_zz_full
```

Heavy runs (full-res, the speed benchmark, the validation sweep) belong on the GPU server; small smoke
tests run locally.

## Input data format

The growth field can be **generated natively** from zigzag params (`zigzag_growth.zigzag_aforms`, see above) —
no C++ needed. The loaders below are for the *other* path: reusing a **C++ export** (e.g. to validate against,
or to reuse the C++ mesh). A case directory has `bilayer_zigzag_*.dat` files:
`init_vertices`, `init_topo_faces`, `init_aform_bot`, `init_aform_top`, `init_bform`, `final_Xc`
(the C++ equilibrium, for the accuracy check), and `energies`. Read via `_cpp_io.py` (vendored). Local copies
are in `cpp_run_zz/`, `cpp_run_zz_full/`, `cpp_run_strip/`; the server has `~/psm_mpg/run_zz{,_full}`.

Two conventions to respect (handled by the loaders):
- **Edge-basis map.** The C++ per-face a-forms are in basis `(e0=v2−v1, e1=v0−v2)`; psm_fast uses
  `(e1=v0−v2, e2=v1−v0)`. The transform is `a_jax = Mᵀ a_cpp M` with `M = [[0,−1],[1,−1]]`.
- **Nondimensionalization.** The energy runs at `Y=1.0` (with `nu`, thickness `t`); absolute energies are
  normalized by a reference `Eref` (the C++ stretching energy) so tolerances are scale-free. For the zigzag,
  `nu=0.33`, `t=5e-4`.

## Key results

- **Accuracy** (`continuation.py`, full-res zigzag, 12,625 pts): Procrustes RMS/√A = **0.06%** vs the C++
  equilibrium (`final_Xc`), from flat. psm_fast's energy is the same DCS formulation as the C++ `libshell`
  core; it's validated against the C++ shape produced by the server's zigzag `bilayer_growth` build (the same
  build/lineage that generated the inverse-design dataset).
- **Speed** (`bench_ewzigzag`, same server, 1 Blackwell GPU vs 128-core Threadripper, both converged to the
  same shape): 24→140→368 s C++ vs 26→32→36 s psm_fast at 3,213 / 12,625 / 25,311 verts → **0.9× / 4.4× /
  10.1×**. The gain grows because continuation keeps psm_fast's iteration count nearly mesh-independent.
- **Goal-2** (`validate_goal2.py`, nx=40): 5/5 pass — strain→curvature 0.05%, pullback machine-precision,
  composition exact; `det(F_p)` volume drift +1.7% at 6 passes (documented, see Caveats); localized-pass
  orientation aliasing ~10% at σ=4·edge.

## Caveats (honest boundaries)

- **β / swell calibration.** The per-pass strain magnitude `s = β·(p/Y_eff)·(contact_a/h)·w` (and the
  bilayer swell `gtop` in the zigzag) is a *calibration input*, not a first-principles prediction. Absolute
  deflections need lab data or a converged contact model to pin. What's validated is everything *downstream*
  of the deposited strain. (The zigzag *geometry* is now native — `zigzag_growth.py` — so reproducing a
  specific inverse-design **dataset record** just needs calibrating that one `gtop` to its STL. **Done** for
  `shape2/zigzag_000001`: `gtop≈0.0024` reproduces it to **1% z-span (6.20 vs 6.26 mm) and 0.98 z-field
  correlation** — `validate_out/dataset_match.png`, `dataset_record_match.py` — all in-JAX, no C++.)
- **Volume non-conservation.** `F_inc = I + s·d̂⊗d̂` has `det = 1+s` (not isochoric); measured drift +1.7%
  at 6 passes. PI decision: document-only at this magnitude; a thinning law (`h ← h/√det`) is the fix if
  strain/passes grow.
- **Localized-pass mesh aliasing.** ~10% orientation-dependent deposit at σ=4·mean_edge; widen σ or refine.
- **Scalable inverse / φ-elimination.** The many-parameter (toolpath-shape) adjoint and a fully
  mesh-independent fast solve both run into the soft edge-director (φ) near-null subspace. Static condensation
  (Schur complement on V) is the candidate fix; the de-risk (`phi_elim_derisk.py`) is mid-stream and its
  current φ-mass/κ numbers are NOT trustworthy (shifted-Lanczos resolution-floor bug) pending a
  Rayleigh-verified redo. Do not cite them.

## See also

- `S0_thinshell_diagnosis.md` — why the solver is slow (thin-shell κ≈1/t², not mesh refinement).
- `REARCH_PLAN.md` — the re-architecture plan + adversarial-review reconciliation.
- `findings.md`, `progress.md`, `task_plan.md` — the running research trail.
- Theory: van Rees, Vouga, Mahadevan, *PNAS* 114(44), 2017 (mirrored under `../paperes/`).
