# task_plan.md — PSM solver rewrite: faster + more robust + C++-matched

## Goal
Re-engineer the PSM thin-shell forming solver to be (1) **much faster** by going GPU-native on the server's Blackwell GPUs, and (2) **more robust + accurate** — matching the validated C++ `PSM2025` reference on the `compare/` **zigzag** (primary) and **strip** (secondary) test cases, *converged*, on *robust* metrics. Language is open (JAX-GPU recommended for inverse-design / autodiff compatibility; C++-GPU alternatives considered). Plan delivered + PI-signed-off 2026-06-04 — now executing (see RE-ARCHITECTURE below).

## Status (2026-06-04): RE-ARCHITECTURE COMMITTED — executing. See `REARCH_PLAN.md` (full plan + agy/advisor reconciliation).
**Reframe:** the bottleneck is L-BFGS *iteration count*, which scales ~linearly with DOF (3k→30k,
12k→120k) — the signature of an *unpreconditioned elliptic solve*. The GPU only sped each iter (3×);
both C++ and JAX run the SAME gradient-only L-BFGS (verified: `Sim.hpp` pure HLBFGS, no Hessian in the
forward operators). The 10× lives in the iteration count = **preconditioning** (mesh-independence) +
optional Newton. One primitive (a preconditioned equilibrium solve) serves all three goals.
**PI decisions (2026-06-04):** (1) run BOTH tracks in parallel, Stage 0 leading. (2) **10× is a HARD
requirement** → commit to the operator/multigrid preconditioner needed for mesh-independence (diagonal
+Wolfe alone won't reach it — both critics agree). Floor in hand = 3× (GPU+continuation).

### Committed phases
- **S0 — discriminating experiment (LEADING, ~1–2 days).** Measure iterations-vs-DOF for
  {baseline, +strong-Wolfe, +diagonal, +mode-imperfection, +operator-precond} × mesh sizes, to isolate
  the *constant* (Wolfe+imperfection) from the *mesh-dependence* (operator precond). Foundational
  artifact: the flat-state stiffness **K₀** (its diagonal = Jacobi precond; lowest eigvec = buckling
  imperfection; K₀ itself = operator precond; its spectrum quantifies the O(h⁻⁴) elliptic diagnosis).
  `stage0_spectrum.py`.
- **S1 — lock the fast+robust solver (goal 1, 10× HARD).** Operator-preconditioned solve: Gauss-Newton
  (SPD, sidesteps the indefinite geometric-stiffness term) or preconditioned Newton-CG with an
  indefinite-safe inner solver (Steihaug/MINRES); mode-aligned imperfection + amplitude/arc-length
  continuation for robustness. Substrate (JAX-GPU vs CPU sparse-direct) chosen by the S0 measurement.
- **S2 — incremental / non-flat multi-pass forming (goal 2, PARALLEL).** Carry per-face plastic state
  `(V, φ, F_p^bot, F_p^top)` — the TWO per-layer SPD rest metrics (each composable via a per-face plastic
  deformation gradient F_p), NOT (ā, b̄) (b̄ indefinite — agy-caught error; the per-layer-SPD form is how
  C++ stores it and makes the SPD/curvature bound the guard rail). Each pass: toolpath→Δ → compose F_p →
  warm-start solve from stored V → springback. Multiplicative F_p = path-dependent (overlapping passes).
- **S3 — differentiable inverse (goal 3, bonus).** Implicit-function-theorem diff through ∇E=0; reuses
  the S1 preconditioned Hessian solve.

---
## (historical milestone) Status: P2 COMPLETE on the zigzag (2026-06-03) — accuracy + speed + robustness ALL met.
**The rewrite (`psm_fast/`) reproduces the C++ reference AND is ~3× faster, from flat, full res:**
- **ACCURACY:** full-res (12625 pts) match to **Procrustes RMS/√A 0.06%** (warm, from-flat, and
  continuation all reach C++; E/E0 = C++ 0.573; φ rms = C++ 0.0024). fp32 warm = 0.00% Procrustes.
- **SPEED:** coarse→fine continuation (`continuation.py`) = **48 s** end-to-end from flat vs the
  **C++ HLBFGS 151 s** (same server: 1 Blackwell GPU vs 128-core CPU) → **~3.1× faster** at 0.06%.
- **ROBUSTNESS:** reaches C++ **from flat** on BOTH cases — zigzag (1.0×, ~60k it) and strip
  (1.000×/0.01% Procrustes at ~100k it; the strip is slower, being more near-buckling). The old
  lifted/scalar operator trapped at 0.5–0.63×. (Earlier "strip traps from flat" was a 40k-iter
  UNDER-CONVERGENCE error, gnorm 26.7 — corrected; it converges to C++.)
- **Key fixes:** the faithful two-layer+mixed+free-director DCS energy (P1); the augmented (V,φ)
  on-device GPU L-BFGS; `edge_dirs` (orient evec by edge_face_a) + `_THETA_SIGN=+1` (secondFF
  matches C++ to 0.8%, `fit_phi_test.py`); coarse→fine continuation (breaks mesh-dependent iters).
**Remaining (optional / P3):** strip case; curvature-field cosine-sim vs `final_curv`; multi-level
+ strong-Wolfe for more speed; package `psm_fast/` as a clean module with tests.

---
## (historical) Status: P1 COMPLETE (2026-06-03). Decisions: STAGED + JAX-GPU.
**P1 result (both gates answered):**
- **GATE 1 PASS** — the two-layer StVK energy WITH the mixed `ab` coupling is faithful: fed
  the C++ equilibrium per-face fundamental forms (dumped from a patched, server-built mpg
  `shell`) into the JAX energy and reproduced all 6 C++ energy components to CV 0.12%
  (constant ratio = Young E); basis cross-check 2e-10. (`psm_fast/validate_secondff2.py`.)
- **GATE 2 = EXPENSIVE PATH** — free directors φ are genuinely part of the C++ model
  (φ_c rms 0.0024 rad ≠ 0; conforming φ=0 under-bends). So P2 must build the augmented
  **(V, φ)** solver, not the cheap V-only conforming reuse.
- Conventions fully pinned: `α = ½·θ_geom(V) + sign·φ`, θ_geom sign `_THETA_SIGN=-1`,
  prefactors `h_aa=t/8, h_bb=t³/24, h_ab=±t²/8`, StVK `α/2, β`, mixed `tr(S)tr(B)+β·tr(SB)`.
  (Edge-ordering between my topology and C++'s differs but is irrelevant to a self-consistent solver.)

## Grounding update (2026-06-03) — verified vs PSM2025_mpg, and what's still a hypothesis
Downloaded the authoritative C++ (`PSM2025_mpg/`, branch feature/multi-patch-growth) and
read the energy. **VERIFIED:** the C++ per-face energy has stretching (`aa`) + bending
(`bb`) + a **mixed `ab` coupling** (`tr(strain_stretch·strain_bend)`) that is present
ONLY for the bilayer layers, not the monolayer — so the reduced-monolayer accuracy gap is
this missing coupling (findings.md). The strategy below (two-layer StVK + mixed term +
free directors) is therefore grounded, not guessed. **STILL HYPOTHESIS (pin in P2):** the
exact prefactor constants (agy's h/8, h³/24, ±h²/8 are structurally right but unpinned),
the θ sign/φ convention, and whether the free-director augmented solve converges without
the gauge/2π-wrap stall that killed the prior `minimize_V_theta`. **CAUTION on agy's
artifacts:** its `psm_fast/dcs_bilayer.py` + `run_diagnostic.py` never matched the C++
energy before it timed out — treat as unvalidated drafts, re-derive from PSM2025_mpg in P2.
**Newton-CG:** agy calls it categorically a trap; that's overstated (Steihaug trust-region
Newton-CG handles indefinite Hessians) — but the pragmatic call stands: start with the
proven on-device L-BFGS + strong-Wolfe, keep matrix-free Newton-CG as an option if L-BFGS
stalls on the augmented (V,θ) system.

## Key Insights from Adversarial Review
The previous plan assumed the accuracy gap could be bridged by patching a monolayer-equivalent $(a_{\text{avg}}, b_r)$ formulation with some "two-layer-offset coupling" term. This is physically and mathematically incorrect:
1. **The reference C++ code does not use a monolayer model.** It models two separate layers (bottom and top), each evaluating stretching and bending at its respective thickness offset ($z = \pm h/2$) using layer-specific rest fundamental forms.
2. **Conforming slaving vs. Free-director DOFs.** Conforming models (slaving edge directors $\theta$ to the vertex dihedrals) introduce severe shear and membrane locking. The C++ solver uses **free-director DOFs** ($\theta$ minimized alongside vertex coordinates $V$). Monolayer-equivalent models with free directors are unstable and collapse to flat because they lack the stretching-bending coupling present in the physical two-layer model. 
3. **Newton-CG near buckling is a mathematical trap.** CG is only defined for symmetric positive-definite matrices. Near buckling thresholds, the Hessian matrix becomes indefinite (possessing negative eigenvalues). Implementing matrix-free trust-region or regularized Newton-CG in JAX is highly complex and inefficient. Quasi-Newton L-BFGS is much more robust here as it implicitly maintains a positive-definite Hessian approximation.
4. **The strip is an ill-conditioned validation case.** The narrow strip sits directly at a buckling bifurcation. Centerline turning in the C++ reference swings wildly from 14° to 712° under refinement. We must validate primarily on the **zigzag dome**, which has a stable curvature field.

---

## Strategy: add the VERIFIED two-layer coupling — diagnose cheap-vs-expensive first

**Separate two things agy bundled (advisor correction):** **(A) the energy fix** — the
per-layer mixed `ab` coupling the monolayer drops (VERIFIED vs `PSM2025_mpg`); and **(B)
free directors** — making $\theta$ an independent DOF, the hard/risky solver part (the prior
`minimize_V_theta` stalled on $\theta$ gauge/2π-wrap; a new augmented GPU solver; the V-only
23× is NOT shown to transfer). The C++ uses free directors, but a **conforming** form
($\theta$=dihedral of $V$, minimize over $V$ only) MAY reproduce it and reuses the existing
fast on-device L-BFGS — prior work rejected conforming only on UNDER-CONVERGED evidence
(0.40× at $\lVert g\rVert$=20). **Which is needed is measurable (P1), not assumed.**

The energy to port (per layer, both at $h_\text{total}$, offset $\pm$):
- **State Vector**: Optimize over both vertex positions $V$ and edge normal directors $\theta$ (augmented state).
- **Energy Function**: Sum the bottom and top layer energies, each containing:
  - Stretching: $h_{aa} \cdot \langle S_{\text{layer}}, S_{\text{layer}} \rangle_e \cdot 0.5 \sqrt{\det A_{\text{rest, layer}}}$ (where $S_{\text{layer}} = A_{\text{rest, layer}}^{-1} A_{\text{cur}} - I$)
  - Bending: $h_{bb} \cdot \langle B_{\text{layer}}, B_{\text{layer}} \rangle_e \cdot 0.5 \sqrt{\det A_{\text{rest, layer}}}$ (where $B_{\text{layer}} = A_{\text{rest, layer}}^{-1} B_{\text{cur}}$)
  - Mixed coupling: $h_{ab} \cdot \langle S_{\text{layer}}, B_{\text{layer}} \rangle_{e} \cdot \sqrt{\det A_{\text{rest, layer}}}$
- **Prefactors**:
  - $h_{aa} = \frac{h}{8}$
  - $h_{bb} = \frac{h^3}{24}$
  - $h_{ab} = \pm \frac{h^2}{8}$ (positive for bottom, negative for top)

---

## Phases

### P1 — DIAGNOSTIC [half-day GO/NO-GO that PICKS the path] — start here
Get the one missing piece of ground truth, then two cheap decisive checks:
- **Dump from C++** (source local in `PSM2025_mpg/`; binary on the server): add a one-line
  dump of the EQUILIBRIUM edge directors $\theta_c$, per-face secondFF, and
  `energy_{aa,bb,ab}` at the final state; re-run `-sim bilayer_growth` on a small mesh.
- **Gate 1 — energy-component match (primary; cause + correctness).** Port the per-layer
  aa/bb/ab energy in JAX, evaluate at $(X_c, \theta_c)$, match each component to
  `*_energies.dat` to ~machine precision. Decoupled from the solver. It pinpoints the
  cause: if even the **monolayer** total already disagrees at $X_c$ → a reduction/prefactor
  bug (cheap, maybe no two-layer port needed); if it matches at $X_c$ but the minimum
  differs → discretization/locking.
- **Gate 2 — $\theta_c$ vs the geometric dihedral of $X_c$ (decides cheap-vs-expensive).**
  Close ⇒ the **conforming** form suffices, free directors unnecessary, keep the fast
  V-only on-device L-BFGS (cheap path). Far ⇒ free directors genuinely matter and the
  augmented $(V,\theta)$ solver is justified (expensive path). ~1 hour settles weeks.
- Caveat: "$\lVert g(X_c)\rVert\to 0$" is valid only if the port is **discretization-exact**
  (same secondFF/edge-basis/quadrature), since $X_c$ minimizes the C++ *discrete* energy.
  Lead with the energy-VALUE match (degrades gracefully); treat $\lVert g\rVert$ as secondary.

### P2 — Build the accurate energy on the path P1 selected
- **Cheap path** (Gate 2 close): two-layer aa/bb/ab energy in conforming form (V-only);
  drop into the existing on-device L-BFGS — likely most of the speed already in hand.
- **Expensive path** (Gate 2 far): augmented $(V,\theta)$ energy + a new on-device
  augmented solver (L-BFGS + strong-Wolfe + $\theta$-gauge handling). **Re-benchmark speed**
  — do NOT assume the V-only 23× transfers to the augmented system.

### P3 — Validate (strictly converged, robust metrics)
- Converged strip+zigzag vs C++: planar amplitude ratio ≥ 0.9, Procrustes RMS/√A, per-face
  curvature-field (`*_final_curv.vtp`) cosine similarity, energy match. Re-calibrate the
  mis-asserting `tests/test_compare_cpp.py`.

### P4 — Speed + robustness + application
- Mixed precision (fp32/fp64), strong-Wolfe, continuation/anchors for from-flat; re-run the
  English-wheel multi-pass on the new core. Matrix-free Newton-CG (Steihaug trust-region)
  considered ONLY if L-BFGS stalls — not assumed in or out.

---

## Validation Metrics (Strictly Converged)
- **Primary Metric**: Procrustes RMS/$\sqrt{\text{Area}}$ (reflection allowed) and planar amplitude (RMS distance of vertices to the best-fit plane) on the **zigzag dome**.
- **Energy Metric**: $E(X_c)$ at convergence must match C++ energies to within 1%.
- **Curvature Metric**: Cosine similarity of the principal curvature fields PrincCurv1/2.

---

## Decisions Needed Before Execution
Measurable technical forks (conforming-vs-free directors, L-BFGS-vs-Newton) are **NOT**
asked — P1 settles them by experiment. The genuine forks only the user can set:
1. **Accuracy ambition** — (a) close the C++ match (fund whatever P1 says is needed, incl.
   the expensive free-director path), (b) ship the GPU speed-up now with documented
   0.6–0.8× accuracy + the diagnostic, or (c) **staged**: run the P1 diagnostic first
   (cheap), then choose (a)/(b) once it reports cheap-vs-expensive. [(c) recommended.]
2. **Language/Platform** — JAX-GPU (recommended: reuses the on-device machinery + the
   partial port; differentiable for inverse design / RL) vs a C++→GPU port (forward-only).
3. **Subfolder name** — default `psm_fast/`.

---
## S0 RESULT (2026-06-04) — COMPLETE. Verdict overturns the committed S1 (no preconditioner needed).
Measured on the validated energy, server GPU, zigzag 3213 + 12625:
- The L-BFGS bottleneck is the thin-shell **kappa~1/t^2 ~ 4e6** (stiff membrane V / soft director phi),
  a FIXED material/thickness conditioning -- NOT the elliptic O(h^-4) mesh-dependence we (and both
  critics) assumed. kappa scales only DOF^0.32; L-BFGS iters 48k->122k = DOF^0.69 (underperforms its
  own sqrt(kappa) ideal ~24x because scalar gamma-scaling can't fix a V/phi block disparity).
- Cheap levers FAIL: oracle mode-imperfection and scalar block-phi precond ~= baseline (no help).
- **Decisive probe:** matrix-free **MINRES** solves the Newton inner system in **~40 iters,
  MESH-INDEPENDENT** (43@19k, 38@75k), because the gradient RHS lives in range(H) and the soft phi-modes
  carry little weight there (kappa mispredicts; clustering is benign). CG chokes (indefinite/near-null).
=> **REVISED S1 (build now):** simplest matrix-free **Newton-MINRES** (NO preconditioner) + amplitude
   continuation (growth 0->full = also goal-2 load-stepping) + line-search/trust-region globalization.
   Est ~4000 HVPs vs L-BFGS 48k-122k -> 10x+ plausible AND mesh-robust. Add a preconditioner ONLY if the
   real solve's measured inner cost proves too high. Multigrid/operator-precond/Gauss-Newton-SPD: NOT
   needed per the probe (keep as fallback). Substrate = JAX-GPU (autodiff HVP is free; covers goal 3).
