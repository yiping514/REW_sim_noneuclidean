# findings.md — PSM solver rewrite: technical context

## The three existing solvers (what we're improving on)
| solver | bending | DOF | speed | accuracy vs C++ |
|---|---|---|---|---|
| C++ `PSM2025` | Discrete Cosserat Shell, per-edge **director DOF** θ, two offset layers, Morley/Weischedel secondFF | (V, θ) | HLBFGS, CPU | **reference** |
| `psm_jax2` scalar dihedral (`operators.py`) | per-edge scalar dihedral (Grinspun DEC) | V | GPU on-device | under-bends ~2× |
| `psm_jax2` lifted "B-op-lite" (`bending_fix.py`) | scalar, geometric rest-dihedral | V | GPU on-device | **under-bends 0.63–0.81× (converged, this session)** |
| `psm_jax2` DCS conforming (`dcs_bending.py`) | full secondFF **tensor**, θ slaved to V's dihedral | V | scipy/on-device | cylinder 1.0×; zigzag ~same as lifted (under-converged 0.40×) |
| `psm_jax2` DCS free-director | full tensor, θ free DOF | (V, θ) | scipy `minimize_V_theta` | **DEPRECATED — collapses to flat** (no V↔θ coupling) |

## The accuracy gap is REAL and CONVERGED (this session, 2026-06-03)
Ran zigzag B-op-lite to full convergence (on-device L-BFGS, GPU fp64, 200k it,
‖g‖→5e-5, dz=0, E flat to 5 figs), warm (seed=C++ shape) and cold (seed=flat):
- Both seeds → the SAME minimum: rigid-aligned RMS **0.000 mm** (seed-independent).
- **E(C++)/E_flat = 0.5506 vs JAX min 0.43408 → C++ shape is +27% ABOVE the JAX min.**
- ‖g(C++ shape)‖ = **167** → C++ shape is not even a critical point of the JAX energy.
- Frame-invariant amplitude (RMS dist to best-fit plane): JAX/C++ = **0.63×**;
  peak-to-peak **0.81×**; Pearson r(z)=0.85 (same zigzag MODE, lower amplitude);
  Procrustes residual 4.69 mm = **1.63% RMS/√area**.
- Artifacts to avoid: **world-frame z-span is orientation-contaminated** (warm/cold
  read 24.6 vs 23.9 mm yet are the same shape); **centerline turning is unstable** (C++
  itself swings 14°→193°→712° from res 0.01→0.005). Use planar amplitude / Procrustes /
  curvature-field.
- Driver: `compare/zigzag_warmcold.py`; figs: `compare/fig_zigzag_warmcold.py`;
  data: `compare/zigzag_warmcold_long.{npz,json}`.

## Reconciliation of prior docs (which contradict each other)
`compare/PHASE_B_HEAVY_RESULTS.md`:
- **BODY (correct):** zigzag B-op-lite 0.67×, DCS conforming 0.40× (both under-converged,
  g=7/20 at 14.6k it); "a REAL gap ... consistent with the missing two-layer-offset
  coupling and/or locking"; "closing the match requires the two-layer-offset bilayer
  energy." agy flags: #1 free-director equivalence breaks, #2 θ gauge/2π wrapping, #3
  prefactor must be pinned on a non-isometric case, #4 membrane/shear locking on the strip.
- **"✅ RESOLUTION" box (WRONG):** claims B-op-lite matches 0.96× (zigzag) / 0.99×
  (strip). This is an 8k-iter under-convergence snapshot — the same artifact this
  session debunked at 200k it. It also misreads E(C++)/E_flat=0.55 as "favorable" when
  the true JAX min is 0.434. `tests/test_compare_cpp.py` currently ASSERTS this wrong
  match → that test is mis-calibrated and must be fixed.
- **Net:** the body is right; the gap is real; the resolution box and the asserting test
  are under-convergence artifacts.

## The physics of the gap (why two-layer offset may matter)
- van Rees Eq. 3–5: bilayer `(a_bot,a_top)` ≡ monolayer `a_avg=(a_bot+a_top)/2`,
  `b_r=3(a_bot−a_top)/(4h)`. EXACT for equal-thickness layers → a *correct* reduced
  monolayer SHOULD match C++. So the gap is either (a) the reduction is mis-implemented
  in psm_jax2 (prefactor h³ scaling, geometric b_r approximation, discretization
  under-resolving), or (b) the two actual offset layers are genuinely needed because the
  reduction's stretching↔bending coupling is lost in the discrete energy.
- C++ `Sim_Bilayer_Growth` builds `CombinedOperator<bottom>` + `<top>`, each with its
  own rest FFF at `h_total`; the bend emerges from offset asymmetric stretching. The
  through-thickness offset coupling is the "one formula not yet extracted"
  (`compare/B_OP_HEAVY_SPEC.md`) — read it from `StretchingOperator<layer>`/`CombinedOperator`.
- **Sharp diagnostic for P1:** with the faithful energy, the C++ shape must become a
  near-critical-point (‖g(Xc)‖→0, E(Xc)≈min). Today it's ‖g‖=167, +27%. That single
  number tells us if a candidate energy is right — no full solve needed.

## Speed facts (from compare/PERF_REPORT.md)
- Host round-trip (scipy/jaxopt ~5 ms/it) WAS the bottleneck → killed by the on-device
  L-BFGS (`compare/ondevice_lbfgs.py`, whole solve in one `lax.while_loop`).
- fp64 on Blackwell = ~70× penalty vs fp32 (workstation card) → use fp32/mixed; fp64
  for tight-tol/inverse only.
- The vertex-dihedral operator is ill-conditioned → ~20k it to converge; only tractable
  at 0.24 ms/it (GPU fp32 on-device). Single-pass nx=128: 4.8 s vs scipy 110.9 s (23×).
- Line search is backtracking-Armijo (not strong-Wolfe) → inflates iteration count.
- → Newton-CG (matrix-free hvp via `jax.jvp`∘`jax.grad`) is the obvious robustness+speed
  lever: attacks the conditioning directly (tens of Newton iters vs 20k L-BFGS). Needs
  trust-region/regularization for the indefinite Hessian near buckling.

## Test data inventory (validation targets)
`compare/strip_exp/` (tag `bilayer_patch`, 1717 pts) and `compare/zigzag_exp/`
(tag `bilayer_zigzag`, 12625 pts, free-edge, 130×160 mm, top layer +0.3%):
- `*_init_vertices.dat` (V), `*_init_topo_faces.dat` (F), `*_init_aform_{bot,top}.dat`
  (per-face rest FFF), `*_init_bform.dat`, `*_init_edgedirs.dat` (flat θ=0),
  `*_init_bc_*` (free edges — clamped-edges file is empty).
- `*_final.vtp` (X_current = deformed shape), `*_final_deformed.stl`,
  `*_final_curv.vtp` (**per-face mean / PrincCurv1,2 / gauss / CurvX,Y — the equilibrium
  curvature field**, the richest output target), `*_energies.dat` (energy values for
  prefactor pinning).
- Readers: `compare/_cpp_io.py`. Basis map C++→psm_jax2: `M=[[0,-1],[1,-1]]`.
- The **C++ `shell` binary is on the server** (`~/psm_bench/cmp/zigzag_exp/shell`) and
  cluster build at `~/workspace/src/PSM2025/build_cmake/` → can re-run `-sim
  bilayer_growth` to dump reference edgedirs/secondFF/energies for any convention check.

## Server (from memory + this session)
- `psm-cluster` (129.105.69.213, user pgu640). 2× RTX PRO 6000 Blackwell (97 GB);
  GPU0 idle. JAX-CUDA venv `~/psm_bench/venv` (Py3.10, JAX 0.6.2 +cuda12). `~/psm_bench/`
  mirrors `compare/` as `~/psm_bench/cmp/` (psm_jax2, ondevice_lbfgs, _cpp_io, test data,
  vtk 9.6.2 all present). ~1.18 ms/it GPU fp64 at 12.6k pts. Use SSH keys; tmux for long
  runs; do NOT put credentials in any file (OneDrive-synced).


## VERIFIED against PSM2025_mpg source (2026-06-03)
Downloaded `feature/multi-patch-growth` (commit ee0a01a) → `simluation_code/PSM2025_mpg/`.
Read the authoritative two-layer DCS energy; it CONFIRMS the missing-coupling hypothesis:

- `CombinedOperator_Parametric.cpp` accumulates THREE per-face terms: `energy_aa`
  (stretching), `energy_bb` (bending), `energy_ab` (MIXED). The `ab` term is summed
  ONLY for the bilayer top/bottom layers (lines 109-111), NOT for `single`/monolayer
  (lines 77-79: aa+bb only). → the mixed coupling is the bilayer-specific term the
  reduced (a_avg,b_r) monolayer drops. Matches dcs_bending.py's "missing two-layer
  offset" note and agy's hypothesis — now verified, not guessed.
- `EnergyHelper_Parametric.hpp` SaintVenantEnergy: density = prefac1·tr(strain)^2 +
  prefac2·tr(strain^2); prefac1=Yv/(1-v^2)*thk, prefac2=Y/(2(1+v))*thk. Mixed term uses
  `trace_12 = tr(strain_stretching * strain_bending)` (line 324).
- Per layer (z-integral of StVK with offset): stretching ~ thk (z^0), bending ~ thk^3
  (z^2), mixed ~ thk^2 (z^1) with SIGN flipping across the midplane (+bottom / -top).
  agy's prefactors (h_aa=h/8, h_bb=h^3/24, h_ab=+-h^2/8) are STRUCTURALLY right; pin the
  exact constants vs `*_energies.dat` in the P2 gate.
- Strain: stretch S = a_rest_layer^{-1} a_cur - I; bend B = a_rest_layer^{-1}
  secondFF(V, theta). theta = FREE per-edge director DOF (minimized with V via HLBFGS).
  The mixed ab term is what couples theta<->V, so the free-director model does NOT
  collapse to flat (the monolayer-reduced free-director form did — dcs_bending.py).

Implication: the accuracy fix = port the per-layer StVK energy WITH the mixed ab term +
free directors, validated to *_energies.dat. The exact prefactor constants + the C++
sign/convention for theta still need pinning (P2) — the binary is on the server, and the
full source is now local in PSM2025_mpg/ to read line-by-line.

## agy review artifacts (UNVALIDATED — treat as drafts)
The agy adversarial review overran into implementation: it wrote `psm_fast/dcs_bilayer.py`
+ `psm_fast/run_diagnostic.py` and ran diagnostics that were STILL MISMATCHING the C++
energy when it timed out. Do NOT trust those as working; they are a starting hypothesis to
verify against PSM2025_mpg in P2. agy also rewrote task_plan.md/progress.md (kept, but its
claims are pending the P2 gate). Its genuinely useful, now-verified contribution: the
two-layer + mixed-coupling structure. Its weaker claim: "Newton-CG is categorically a trap"
— overstated (Steihaug trust-region Newton-CG handles indefinite Hessians); treat as a
trade-off, not a verdict.


## COMPLETE C++ energy spec — PINNED (P1, 2026-06-03)
Per face, summed over layers L in {bottom, top}, both at thickness = h_total. Verified
against PSM2025_mpg: CombinedOperator_Parametric.cpp (assembly), EnergyHelper_Parametric.hpp
(SaintVenantEnergy, lines 414-479), MaterialProperties.hpp (factors).

Thickness moments (EnergyHelper lines 427-438) -- agy's prefactors EXACTLY confirmed:
  h_aa = (single?1:0.5)*t/4         -> bilayer t/8
  h_bb = (single?1:0.5)*t^3/12      -> bilayer t^3/24
  h_ab = (single?0: bottom?+1:-1)*t^2/8   -> bilayer +-t^2/8   (THE missing monolayer term)
Material (MaterialProperties.hpp 43-51, isotropic): prefac1 = 0.5*Y*nu/(1-nu^2) = alpha/2;
  prefac2 = 0.5*Y/(1+nu) = beta.  (energy uses 1/2 ||.||^2_e StVK convention.)

Per layer L (aform_bar_L = per-layer rest FFF = a_bot or a_top from the .dat dumps;
bform_bar = rest secondFF = 0 for flat rest):
  a_cur    = current FFF from V (edge dot products, edge basis e1=v0-v2, e2=v1-v0)
  secondFF = secondFF(V, theta)         [dcs_bending.py second_fundamental_form, validated vs cylinder]
  S = aform_bar_L^{-1} * a_cur - I       (stretching strain)
  B = aform_bar_L^{-1} * secondFF        (bending strain)
  stretching_energy_L = h_aa * (prefac1*tr(S)^2 + prefac2*tr(S^2)) * area
  bending_energy_L    = h_bb * (prefac1*tr(B)^2 + prefac2*tr(B^2)) * area
  mixed_energy_ab_L   = h_ab * (mixed elastic inner product of S,B; trace_12=tr(S*B)) * area   [bilayer only]
E_total = sum_faces sum_{L in bot,top} (stretching + bending + mixed_ab)

Gate-1 targets (compare/*_energies.dat) -- strip (bilayer_patch):
  bottomstretching_aa= 4.7176e-13  bottombending_bb= 3.3946e-13  bottommixed_ab= -6.5028e-13
  topstretching_aa   = 9.7803e-13  topbending_bb   = 3.3765e-13  (topmixed_ab in file)
  zigzag analogous (5.26e-12 / 2.86e-12 / -5.37e-12 / 7.88e-12 / 2.85e-12 / ...).
Note bottommixed_ab < 0: sign = h_ab(+for bottom) * tr(S*B) with tr(S*B)<0; energies.dat
gives the exact signed value -> validates the mixed coefficient + theta convention.

OPEN for the port (resolve by matching energies.dat, no server needed):
  (1) exact mixed-norm coefficient -- the "ab+ba split -> extra 1/2" note (getStVenantFactor_1_d12)
      means mixed norm likely = prefac1*tr(S)*tr(B) + prefac2*tr(S*B) (NO factor 2). Confirm
      by matching bottommixed_ab to ~machine precision.
  (2) theta/phi sign convention for the equilibrium directors: get theta_c = argmin_theta
      E(Xc,theta) at fixed V=Xc; if E-components then match energies.dat, the convention is right.

## P1 status (2026-06-03)
- DONE: energy fully pinned + verified; Gate-1 targets in hand (energies.dat, 6 components);
  Gate-1/Gate-2 method is SERVER-FREE (minimize ported energy over theta at fixed V=Xc, then
  compare components to energies.dat and theta_c to dihedral(Xc)).
- NEXT: write psm_fast/dcs_bilayer_energy.py (the pinned per-layer aa/bb/ab energy, reuse
  dcs_bending.second_fundamental_form + _cpp_io loaders + the M=[[0,-1],[1,-1]] basis map),
  then psm_fast/p1_gate.py: (Gate1) min_theta E(Xc,theta) -> match 6 components to energies.dat;
  (Gate2) compare theta_c to geometric dihedral(Xc) -> conforming (cheap) vs free (expensive).

## STAGE 0 SPECTRUM (2026-06-04) — OVERTURNS the elliptic-mesh-dependence hypothesis
Flat-state Hessian is UNUSABLE: the dihedral angle is singular at exactly flat (|na-nb|->0 with the
1e-24 floor blows the 2nd derivative to ~1e35); ARPACK never converged (190511 iters). This is agy's
Q1 coordinate-singularity point, concretely. => linearize at the SMOOTH solution Xc instead.

Stiffness at Xc (matrix-free HVP, scipy eigsh, server GPU), zigzag:
  3213 pts (19051 DOF): lambda_max=4.484e-3, smallest-non-rigid=1.54e-7, kappa=2.91e4
  12625 pts(75299 DOF): lambda_max=4.488e-3, smallest-non-rigid=1.46e-7, kappa=3.08e4
  SCALING: DOF x3.95 -> kappa x1.06  => kappa ~ DOF^0.04  ==> MESH-INDEPENDENT.

**This contradicts the advisor + agy + my own O(h^-4) diagnosis.** The asymptotic conditioning does
NOT grow with mesh. kappa~3e4 (and the V/phi diagonal disparity is ~1e6) is a FIXED, mesh-independent
scale mismatch -> the kind a CHEAP diagonal/block preconditioner fixes, NOT what multigrid is for.
=> HYPOTHESIS FLIP: the reported iter blow-up (3k->30k, 12k->120k) is a FROM-FLAT TRANSIENT (saddle
escape + buckling navigation), addressed by mode-imperfection + continuation + block(V/phi) precond --
all cheap. The expensive operator/multigrid preconditioner may be UNNECESSARY for 10x.
CAVEAT (verify, don't over-trust): (a) linearized at Xc with phi=0 (not the exact min); (b) the rigid
threshold rtol=1e-7*lmax=4.5e-10 may mis-bin soft phi-modes (phi diagonal ~1e-9); (c) phi diagonal
underestimates phi stiffness (off-diag coupling) -> naive Jacobi on phi may over-scale. DECISIVE test
= the from-flat ITERATION COUNT per lever (stage0_levers.py), which is independent of these caveats.

### CORRECTION (same day): the kappa/lambda_min above is UNRELIABLE (bad spectral shift)
The shift sigma = lambda_max*1.01 + 1.0 ~ 1.005 is HUGE vs the eigenvalues (<=4.5e-3), so (sigma*I - A)
has all small eigenvalues clustered in a 0.4%-wide band near sigma -> Lanczos cannot separate them ->
the returned "smallest eigenvalues of A" (1.5e-7) are likely noise, and their mesh-independence is an
artifact of the same tol/shift, NOT physics. WHAT STANDS: lambda_max=4.48e-3 mesh-independent (direct
which='LA', reliable; consistent with O(1) stiffness entries since area~h^2 cancels (d strain/dV)^2~1/h^2).
WHAT DOES NOT: the kappa=3e4 "mesh-independent" claim. Fix = sigma=lambda_max*1.02 (just above lmax) for
a resolved small-end; re-run later. REGARDLESS: the from-flat ITERATION COUNT (stage0_levers, running)
is the decisive, shift-free test of mesh-dependence. Do not lean on the spectrum kappa until re-run.

## STAGE 0 LEVERS (2026-06-04) — cheap levers DO NOT help; iteration count is the wall
Instrumented L-BFGS (energy-convergence stop: |E - E_cpp|<0.3%, robust to the flat-gnorm plateau).
Small mesh (3213, 19051 DOF), energy descends E_flat/E0=1.762 -> E_cpp/E0=0.574 (descent confirmed):
  baseline           47733 iters, 31s, Procrustes 0.218%
  imperf (oracle Xc-flat seed)  49106 iters  -- NO improvement vs baseline
  blockprec (phiscale=1040)     47159 iters  -- NO improvement
  imperf+blockprec              49456 iters  -- NO improvement
=> (a) saddle-escape is NOT the cost: seeding the TRUE buckled direction didn't cut iters, so the ~48k
   are spent grinding toward the min (conditioning), not branch-finding -> imperfection injection
   (agy's emphasis) does not help here. (b) V/phi block-diagonal precond ineffective: the phi diagonal
   under-estimates phi stiffness (off-diag coupling) so Jacobi over-corrects -> confirms 'diagonal weak'.
=> the iteration count (~48k to 0.3% energy / 0.22% Procrustes) is a hard wall that NO cheap lever moves.
   To get 10x we must cut 48k -> hundreds, which needs a real preconditioned 2nd-order (Newton/Gauss-
   Newton) method. The cheap path is looking dead; the critics' "you need the operator preconditioner"
   is being confirmed -- pending the big-mesh SCALING number (running: does 48k stay ~48k or ~4x?).

## STAGE 0 COMPLETE (2026-06-04) — the bottleneck is thin-shell kappa~1/t^2, NOT mesh-dependence
Fixed-shift spectrum (reliable) + big-mesh iteration count together resolve it:
  kappa: 2.62e6 (19051 DOF) -> 4.10e6 (75299 DOF)  = DOF^0.32  (WEAK mesh-dep, NOT O(h^-4)=DOF^2)
  smallest non-rigid eigs ~1e-9 == the phi (director/bending) DOFs (phi diagonal ~1e-9).
  kappa ~ lambda_max_V / lambda_min_phi ~ 4.5e-3 / 1e-9 ~ 4e6  ==  1/t^2  (t=5e-4 -> 1/t^2=4e6) !!
  => the conditioning IS the thin-shell membrane(O(t))/bending(O(t^3)) stiffness ratio: a FIXED,
     ~mesh-independent MATERIAL/THICKNESS property. This is the classic thin-shell ill-conditioning,
     well-known in shell FEM -- NOT the elliptic O(h^-4) mesh-dependence the advisor+agy+I assumed.
  Iterations (energy-conv 0.3%): baseline 47733 (19k) -> 122181 (75k) = DOF^0.69. L-BFGS underperforms
     ideal CG (sqrt(kappa)~1600) by ~24x -- scalar gamma-scaling can't fix a V/phi BLOCK disparity.
  Cheap levers FAIL: oracle imperfection (49106) and scalar block-phi precond (47159) ~= baseline.
  Wall: direct from-flat GPU L-BFGS = 224s (big mesh, 0.138%) LOSES to C++ HLBFGS 151s. The 3.1x win
     was continuation ONLY (48s). Direct L-BFGS is not competitive.
=> REVISED S1 LEVER (overturns the multigrid plan): kill the thin-shell kappa~1/t^2 with a phi-AWARE
   preconditioner -- block precond with an EXACT phi-block solve (not scalar/diagonal), OR static
   condensation / elimination of the director DOFs phi*(V) -> a reduced, well-conditioned V-problem --
   inside a Gauss-Newton/Newton-CG. Multigrid NOT needed (mesh-dep is weak). Continuation (amplitude
   load-stepping) for from-flat robustness. This is more tractable than the multigrid path.

## STAGE 0 CG/MINRES PROBE (2026-06-04) — unpreconditioned Newton-MINRES is VIABLE
Probe = inner-solve cost a Newton step pays = iters of Krylov to solve H(x*) dx = b at a ~stationary
point (relaxed from Xc; ||g|| ~3e-10). Subtlety: a RANDOM b is ill-posed -- the ~1e-9 soft phi-modes
act numerically-null vs lambda_max~4.5e-3, so random b is mostly outside range(H) (MINRES stalled at
res 0.71). The Newton RHS is the GRADIENT, which lives in range(H). Correct probe: b = H@r (in range).
RESULT (b in range):
  MINRES: 43 iters (19051 DOF) -> 38 iters (75299 DOF) to res 6e-4  == CHEAP and MESH-INDEPENDENT.
  CG:     4000+ iters (slow) -- CG chokes on the indefinite/near-null soft-phi space; MINRES doesn't.
=> the huge kappa~4e6 DOES NOT BITE: soft phi-modes carry little weight in the gradient RHS, MINRES
   reduces the residual on the well-conditioned bulk in ~40 iters regardless of mesh (clustering >> kappa).
=> VERDICT: unpreconditioned matrix-free **Newton-MINRES** is viable -- ~40 mesh-independent inner
   iters/step, NO phi-preconditioner needed. Est ~4000 HVPs total vs L-BFGS 48k-122k -> 10x+ plausible
   AND mesh-robust (vs L-BFGS DOF^0.69). MINRES (not CG) because H is indefinite from-flat / near-null.
=> S1 BUILD (simplest-thing-first, advisor-endorsed): matrix-free Newton-MINRES + amplitude continuation
   (growth 0->full, also = goal-2 load-stepping) + line search/trust-region globalization. Measure vs
   L-BFGS on BOTH meshes; add a preconditioner ONLY if the real solve's inner cost proves too high.

## S1 NEWTON BUILD (2026-06-04) — the REAL bottleneck is buckling-amplitude growth, not local cond.
Built matrix-free Newton-MINRES + amplitude continuation + (hybrid) L-BFGS warm. Tests on 3213:
- Continuation from flat+tiny-imp: stays near-flat (amp 0.02mm) -- tracks the UNBUCKLED branch (Newton
  finds the nearest stationary pt = the unstable fundamental branch, not the buckled one). Pitchfork.
- Newton from straight-line imp=0.8 seed (amp 6.7mm): ||g|| 1e4->1.0 (tight inner) but amp STAYS 6.8mm,
  Procrustes 0.585% -- polishes in-plane/phi but does NOT advance the buckling amplitude.
- Hybrid L-BFGS 8k warm -> amp only 1.37mm (16% buckled!) -> Newton polish: ||g|| 46->0.76, amp stays
  1.38mm. L-BFGS spends MOST of its 48k iters slowly GROWING the amplitude 0->8.4mm along the soft mode.
=> KEY CORRECTION to S0 optimism: the ~40-iter MINRES inner cost was measured AT the solution (a true
   near-equilibrium). It does NOT reflect the GLOBAL cost, which is growing the buckling amplitude along
   the near-zero-curvature soft mode -- a global continuation problem. A LOCAL Newton polish does not
   accelerate this (it corrects local DOFs; the amplitude is a soft global mode). Both L-BFGS and the
   C++ HLBFGS are bottlenecked here -- it's intrinsic to following the soft buckling path.
=> PROPER FIX = predictor-corrector / ARC-LENGTH continuation: the PREDICTOR (tangent dV/ds = -H^-1
   dg/ds along the amplitude ramp, one linear solve) grows the amplitude in BIG controlled steps along
   the buckling tangent; the Newton-MINRES CORRECTOR (cheap, ~40 iters) cleans up each step. This is the
   standard buckling method and is where a 2nd-order method actually wins. NOT a local Newton polish.
   Alternative: dynamic relaxation (inertia+damping). Reconciling with advisor before building this.

## S1 NEG-CURVATURE TEST (2026-04 advisor's gate) — no clean quick 10x; surface to PI
At the under-buckled L-BFGS-8k state (amp 1.407mm, ||g||=28.9), H(x*) has NO negative eigenvalues
(smallest found +5.17; lambda_max 3.4e8 normalized; kappa~6.6e7). So the advisor's clean "flip the few
negative modes" fix does NOT apply here -- there are no negatives to flip at amp 1.4mm. The difficulty
is two-fold and subtler: H is INDEFINITE at flat (negative buckling mode -> plain Newton steps toward the
saddle, won't leave the flat branch) but POSITIVE-DEFINITE once partially buckled, where the soft-mode
Newton step OVERSHOOTS the strongly-nonlinear post-buckling landscape and the line search caps it ->
slow amplitude growth. Both L-BFGS and C++ HLBFGS pay this. No clean quick win => per advisor, SURFACE
TO PI; bank the 3.1x floor + the (genuinely strong) S0 thin-shell-kappa diagnosis, and let the PI choose:
(a) invest in proper buckling continuation (arc-length predictor-corrector + neg-curv handling at flat) for
an uncertain 10x; (b) multilevel continuation -- pay the buckling cost at the COARSEST level then
prolongate+Newton-polish up (advisor's note; likely beats 3.1x more cheaply); (c) pivot to goal-2
(non-flat/incremental forming -- untouched, equally PI-important, ships on the current solver).

## GOAL-2 DEMONSTRATED (2026-06-04) — incremental multi-pass forming on the VALIDATED energy
multipass_forming.py connects the existing psm_jax2 plasticity (per-layer multiplicative F_p) +
english_wheel (toolpath->rank-1 F_inc, current-config contact + rest-frame pullback) to the VALIDATED
dcs_bilayer_energy.total_energy_VPhi + (V,phi) L-BFGS (build_lbfgs_param, params=(a_bot,a_top) threaded
so it compiles ONCE). 6 parallel passes, 0.1x0.1m plate, nx=40:
  pass 1->6: amp 2.94 -> 5.01 -> 6.50 -> 7.70 -> 8.50 -> 8.87 mm (MONOTONIC progressive forming);
  kappa*h 0.022->0.072 (<<1.5 bound); accumulated eps_p 0.070; SPD maintained; 59s total (~9s/pass).
DEMONSTRATES all goal-2 requirements: non-flat start (passes 2-6 warm-start from the bent shape),
accumulated plastic strain (multiplicative F_p across passes), new eigenstrain per toolpath, per-pass
springback, on the FAITHFUL energy (not the old under-bending lifted operator), with SPD + curvature
guard rails. Figure: multipass_out/multipass_forming.png.
KEY FIX (same physics as goal-1 buckling): a perfectly flat sheet is an UNSTABLE critical point under a
bending eigenstrain (at flat secondFF=0 -> bending energy & its out-of-plane gradient vanish -> the
solver relieves the stretch IN-PLANE and never bends; amp stayed 0.000mm). Seed a tiny curl imperfection
(2e-5 m, along the pass/stretch direction) when near-flat -> pass 1 bends; later passes warm-start bent.
This is physical (the real wheel pushes the sheet out-of-plane). Each warm equilibration still ~15-18k
L-BFGS iters (the thin-shell soft-mode conditioning from S0) -- the goal-1 speedup would compound here.

### agy review of goal-2 (2026-06-04) — verdicts (real fixes vs caveats vs reassurance)
ACCEPT/FIX (real accuracy bug): (2) CHORD EFFECT -- the toolpath is 2 waypoints with z set to nearest
  vertex at the ENDPOINTS only, so the segment is a straight 3D chord; as the sheet curves it deviates
  from the surface -> inflates d_F -> attenuates the Gaussian contact weight on curved regions. Fix:
  discretize the path into many waypoints each projected onto the current surface (follow the surface),
  or define the path in rest/parametric coords. Cheap, worth doing.
ACCEPT/REFINE (modeling): (1) the imperfection seed is an arbitrary sinusoidal curl that biases the
  pass-1 bifurcation. Better = physically-motivated seed (the wheel's out-of-plane push direction) or
  the computed lowest buckling eigenmode. (Note: the run still found a SADDLE, not a forced cylinder,
  so the bias was mild -- but document it.)
CAVEATS (document, fine for the gentle demo): (3) warm-start across passes can trap a metastable shape
  at a snap-through (mitigate: smaller increments / perturb); (4) single-step plastic deposition ignores
  intra-pass residual-stress/hardening evolution -> small errors where passes overlap/cross (mitigate:
  sub-step within a pass); (5) Y=1 is fine for FREE springback (shape is Y-independent) but must be real
  if adding gravity/clamps/contact; (6) high-curvature locking/inversion risks -- already guarded by the
  SPD + |kappa|h<1.5 checks; far away at the demo's kappa*h~0.07.
REASSURANCE (agy checked the source): basis match (per_layer_metrics == energy edge basis, direct feed)
  CONFIRMED; the StVK prefactor/curvature factor-of-4s are self-consistent (energy already validated to
  0.06% vs C++ independently). => the demo is correct; (2) and (1) are fidelity improvements, surfaced to PI.

### Chord fix verified (2026-06-04) — agy's catch was real and significant
Surface-following toolpath (41 waypoints, each z-projected onto the current surface) vs the old 2-point
chord: pass-6 amp 11.69mm vs 8.87mm (+32%). Pass 1 (flat) identical (2.94mm); divergence grows with
curvature -- the chord under-deposited strain on curved regions exactly as predicted. Now faithful.

## GOAL-3 DEMONSTRATED (2026-06-04, bonus) — differentiable inverse design; adjoint unifies with goal-1
goal3_inverse.py: forward map pressure -> single-pass eigenstrain a(p) -> elastic equilibrium V*(p).
- INVERSE DESIGN WORKS: tune pressure to hit a target formed amplitude. target 5.0mm -> reached 4.994mm
  in ONE Newton-on-amplitude step (p 2.0e8->3.04e8 Pa). Forward model end-to-end differentiable.
- SCALABLE ADJOINT (implicit-function-theorem, d(amp)/dp = -(d amp/dx) H^-1 (dg/dp)) is BLOCKED: the
  RHS d(amp)/dx has an irreducible component in the soft-phi near-null space, so H z = b is ill-posed.
  Reg sweep: no epsilon recovers the true gradient (small reg: minres res 0.84 unconverged, ~83% error;
  large reg: converges but biases gradient to ~0, ~99% error). FD gives the truth (1.6e-8 mm/Pa).
- UNIFYING FINDING: the soft-director (phi) near-null space is the COMMON obstacle to (a) the goal-1 fast
  forward solve and (b) the goal-3 scalable adjoint. Measured 3 independent ways now (goal-1 spectrum
  kappa~1/t^2; goal-1 MINRES probe needing in-range RHS; goal-3 adjoint ill-posed). ONE FIX -- phi
  elimination / static condensation (Schur complement on V) -- unlocks BOTH: a well-conditioned V-only
  operator for fast Newton AND a well-posed V-only adjoint for scalable many-parameter inverse design.
  For 1 parameter, FD is fine (shown); for many (toolpath shape), the phi-eliminated adjoint is the path.

## PHI-ELIMINATION DE-RISK (2026-06-04) — phi_elim_derisk.py — HYPOTHESIS OVERTURNED (the gate did its job)
Ran the 1-hr gate before building static condensation: are the soft near-null Hessian modes phi-DOMINANT?
Linearized H at a relaxed point near Xc (zigzag, ||g||=13.6, nDOF=19051: V=9639, phi=9412); softest 20 modes
via shifted Lanczos; phi-mass = ||v_phi||^2/||v||^2. RESULT: lam_max=3.41e8; softest two modes ARE phi
(lam=2.1, 9.5; phi-mass 0.995, 0.973) but EVERY other soft mode (lam=121..1e4) is V-DOMINANT (phi-mass ~0.00-0.01).
Mean phi-mass of the softest 20 = 0.099. => the soft near-null subspace is V-DOMINANT, NOT phi-dominant.
CONSEQUENCES (correcting the earlier "unifying finding", which was too clean):
- Condensing phi removes only the 2 ultra-soft director modes -> kappa 1.6e8 -> ~2.8e6 (a real ~57x improvement)
  but the BULK of the softness is V BENDING modes (the thin-shell 1/t^2 out-of-plane compliance; 2.8e6 ~ 1/t^2),
  which condensation does NOT remove. So phi-elimination is a PARTIAL win, NOT the clean fix hypothesized.
- The goal-3 amplitude adjoint: d(amp)/dx is PURE-V (amplitude = z-coords only) -> ORTHOGONAL to the pure-phi
  soft modes. So phi was never the blocker for that objective; the V-bending softness is. phi-elimination would
  not have targeted the right modes. (Earlier "phi-near-null unlocks goals 1 AND 3" = WRONG; corrected here.)
- The TRUE common obstacle is the thin-shell V-bending softness (kappa~1/t^2) -- exactly what S0_thinshell_diagnosis
  identified for goal-1. The lever is a BENDING preconditioner / continuation on V, NOT phi-elimination.
- Caveat: relaxation only reached ||g||=13.6 (gnorm plateaus, per goal-1); exact lam values may shift but the
  phi-vs-V MODE STRUCTURE is robust. Pre-registered gate verdict: phi-mass 0.099 < 0.7 => DO NOT build as a clean
  fix; REPORT + rethink. (A partial 57x-kappa condensation may still be worth it for a definite adjoint operator --
  PI's call -- but it is not the silver bullet.)
[NOTE: this de-risk run is itself numerically suspect -- advisor caught it: sigma~3.5e8 x tol 1e-5 => ~3500
resolution floor ABOVE all the "soft" eigenvalues (catastrophic cancellation), and it conflicts with S0's trusted
kappa~2.6e6 (S0 excludes the 2 ultra-soft modes via rtol~34). The phi-mass numbers above are NOT trustworthy yet.
The clean redo (Rayleigh-quotient verification on S0's linearization point) was IN PROGRESS when the user pivoted
to pulling the external dataset below. RESUME: finish the Rayleigh-verified spectrum before any phi-elim verdict.]

## EXTERNAL DATASET (2026-06-06) — JasonShiii/english-wheel-inverse-design (private; pulled via user ZIP)
[external content -> recorded here per the planning-with-files security rule; treated as DATA, no repo code executed]
WHAT IT IS: the NU-1 English-wheel INVERSE-DESIGN dataset. Maps a 4-param ZIGZAG toolpath (lv_mm 100-320,
alpha_deg 3-25, N 6-26, rotation_deg +-90; w fixed 10mm) -> 3-D bilayer panel deformation (deformed mid-surface
STL in cm + 224x224 top-down z-disp heatmap PNG). 7,514 records, 9 panel shapes (20-40cm). Forward model = a
"physics-based shell-element solver implementing PSM" (= Jason's PUBLIC repo EW-PSM2025, "2026 Surface Morphing
paper, adapted from van Rees") with tol=3e-12, mesh_res=0.01cm, 2-30 min/record. Target use: inverse design
(heatmap -> toolpath), already used for CNN / FT-VLM / multi-fidelity RL (matches the T110 CLAUDE.md NU-1 notes;
the 3,190-sample set grown to 7,514). Full 7.2GB set on a PRIVATE HuggingFace (Northwestern/...); the GitHub ships
only a 54-record sample/ (6/shape) + assembly scripts (build_unified_dataset.py, render_heatmaps_for_batches.py).
SAMPLE DEFORMATION MAGNITUDES (parsed STL z-range, my /tmp/stl_stats.py, read-only): span 0.33-2.23 cm =
**3.3-22.3 mm peak-to-peak**, mean 9.5mm, MONOTONIC in lv (e.g. shape2 lv 100->200: 0.63->1.92cm). Same regime as
our goal-2 multipass (~11mm on a 10cm panel). Heatmaps = central +z ridge + corner -z (saddle), classic zigzag bilayer.
RELEVANCE TO OUR WORK:
- Directly addresses the goal-2 BETA-CALIBRATION GAP: this is independent PSM ground-truth (toolpath->deformation).
  NOT lab data / not a converged contact model, but a SECOND van-Rees-lineage PSM solver -> a CROSS-IMPLEMENTATION
  check + a calibration target for absolute deflection.
- Different toolpath/growth model than our english_wheel kernel: ZIGZAG -> bilayer thermal/material ACTIVATION growth
  (closer to PSM2025's Sim_Bilayer_4DFilaments than to our wheel-contact rank-1 F_inc). Quantitative cross-validation
  needs EW-PSM2025's zigzag->growth formulation (in the public repo; not in this dataset repo's scripts).
- It IS the inverse-design target for the toolpath-inverse prize (the motivation for phi-elimination): (deformation,
  toolpath) pairs to validate a differentiable forward model + test deformation->toolpath.
LOCATION: zip in simluation_code/english-wheel-inverse-design-main.zip; extracted to /tmp/ew-inverse (scratch, not
OneDrive). NOT committed/kept in the workspace yet -- pending PI decision on use.

## CROSS-VALIDATION + SPEED BENCHMARK (2026-06-06) — PI chose "cross-validate our solver" + "benchmark speed gain"
ORIENTATION of EW-PSM2025 (public, /tmp/ew-psm, the dataset's forward solver):
- It is the UNMODIFIED PSM2025 core (README: "PSM_2025 ... 2025 Surface Morphing paper, adapted from van Rees";
  src/simulations = main, Sim_Bilayer_4DFilaments, Sim_MonoLayer_Growth, Sim_IOops -- IDENTICAL to our PSM2025;
  grep finds NO zigzag/english/wheel/EW in src). The dataset STLs are written by Sim_Bilayer_4DFilaments
  (WriteSTLVolumetricCurved). So EW-PSM2025 C++ == our PSM2025 C++ (the reference psm_fast already matched to
  0.06% in goal-1).
- The zigzag (lv,alpha,N,rotation,w) is fed as a bilayer FILAMENT PRINT PATH (.dat, like the 4D-printing SVGs),
  consumed via -fname_bot/-fname_top + FilamentLayerConfig swell factors. BUT the zigzag-params -> .dat / growth
  conversion + the SWELL MAGNITUDE are NOT in EW-PSM2025 (printpaths/ has only catenoid/helicoid/orchid/... SVGs,
  no zigzag) NOR in the dataset repo (only assembly scripts). They live in the PRIVATE upstream repo. => I cannot
  EXACTLY replicate their growth field without reverse-engineering the zigzag path geometry + calibrating the swell.
IMPLICATION for the two asks:
- SPEED BENCHMARK (clean, achievable): EW-PSM2025 C++ ≡ PSM2025 C++. Build/run a zigzag-bilayer case at the
  dataset regime (mesh_res=0.01cm -> 10k-40k tris, the actual NU-1 scale) and time C++ vs our psm_fast on the SAME
  growth field. Extends the goal-1 3.1x result to the real zigzag-bilayer problem at scale, on the server.
- ACCURACY: (B) run C++ and psm_fast on the SAME constructed zigzag-bilayer growth -> Procrustes (validates the JAX
  rewrite == reference on this problem; partly re-does goal-1 at the dataset regime). (A-gold) reconstruct the
  zigzag path geometry + CALIBRATE the swell magnitude to one dataset STL, then check reproduction of OTHER STLs
  (different lv/shapes) -> this would close the goal-2 beta-gap AND cross-validate vs the independent dataset, but
  needs reverse-engineering the zigzag->growth (geometry reconstructable; swell = the 1 calibrated free param).
DIFF RESULT: EW-PSM2025/src is BYTE-IDENTICAL to our PSM2025/src (0 differing source files; only CMakeLists differs).
=> circularity CONFIRMED (not assumed). Accuracy "cross-validation" vs this dataset is circular (their solver IS our
reference); the only new accuracy content is beta-MAGNITUDE calibration. SWELL ANCHOR: none for zigzag (only the
4D-printing testcases' topswellfac 1.2 in run_all_4dprinting_testcases.sh) -> A-gold stays DEFERRED.
SPEED BENCHMARK STATUS (user's explicit ask, 2026-06-06): the existing goal-1 result already IS "psm_fast vs the
dataset's solver", because EW-PSM2025 C++ == our PSM2025 C++: psm_fast coarse->fine continuation 48s vs C++ HLBFGS
151s on the full-res zigzag-bilayer (12625 pts), SAME server (1 Blackwell GPU vs 128-core Threadripper), both
reaching the same shape (0.06% Procrustes) = ~3.1x. Caveat (advisor): the 3.1x uses continuation (algorithmic) vs
single-level C++ -- state like-for-like; the C++ DID converge to the reference here (unlike the old 7.D Part B
soft-material stall). Dataset README: their solver 2-30 min/record; ours tens of s -> consistent. Existing harness
in compare/ (bench_ondevice.py, compare_cpp_ondevice.py, server_sweep.sh, PERF_REPORT.md, zigzag_exp/).
BLOCKER: psm-cluster (129.105.69.213) SSH TIMES OUT (5 attempts, 2026-06-06) -> campus-internal host, needs VPN/box
up. FRESH dataset-scale runs (meshes to ~40k tris + convergence guard + clean table/figure) are QUEUED for when the
server returns. No misleading local CPU-JAX-vs-C++ run (the gain is GPU-driven).

## SPEED BENCHMARK RESULT (2026-06-06) — server back; ran it. /tmp/bench_ewzigzag.sh -> ~/bench_ew, ~/bench_ew.log
KEY CORRECTION: the C++ binary with -sim bilayer_growth (zigzag) is ~/psm_mpg/PSM2025/bin/shell (NOT
~/workspace/src/PSM2025/bin/shell, which is the base build = IO/4dfilaments/monolayer only). So three C++ versions:
public EW-PSM2025 + local PSM2025 (no zigzag) vs the server ~/psm_mpg/PSM2025 build (HAS zigzag bilayer_growth =
the dataset's generator lineage). Used the latter as the C++ baseline.
SETUP: SAME zigzag-bilayer case (N=10, alpha 9.13deg, lv 140mm, w 10mm, gtop 0.003, 0.13x0.16m panel, h 5e-4,
tol 3e-12), swept -res {0.02,0.01,0.007} -> nV {3213, 12625, 25311}. C++ HLBFGS to convergence on the 128-core
Threadripper (ALL returned HLBFGS=2, genuine min -- guard satisfied). psm_fast = coarse->fine continuation on 1
Blackwell GPU (continuation.py), Procrustes vs the C++ Xc.
RESULTS (wall s; gain = C++/psm_fast):
  nV=3213  : C++ 24.4  psm_fast 26.1  -> 0.93x  (psm_fast's 40000-iter from-flat COARSE solve = a ~26s floor)
  nV=12625 : C++ 140.3 psm_fast 31.7  -> 4.4x   Procrustes 0.47%
  nV=25311 : C++ 368.1 psm_fast 36.3  -> 10.1x  Procrustes 0.25%
INTERPRETATION: the gain is a SCALING effect -- C++ HLBFGS time grows superlinearly (24->140->368s; mesh-dependent
iteration count) while psm_fast continuation stays ~flat (26->32->36s; the continuation breaks the iteration
scaling + GPU parallelism). So ~1x at tiny mesh, 10x at dataset scale (25k verts ~ 50k tris = the dataset's upper
range). Dataset README: their solver 2-30 min/record -> consistent (their slowest = largest meshes, where the gain
is biggest). HONEST: at small mesh psm_fast is NOT faster (the 26s coarse-solve floor); the win is at scale.
ACCURACY here = REWRITE-FIDELITY (psm_fast reproduces the C++ shape to 0.25-0.47% Procrustes), NOT an independent
check (same solver core). beta-calibration vs the dataset's absolute deformations stays the separate (circular/
gated) question. Like-for-like caveats: psm_fast uses continuation (algorithmic) vs single-level C++; both converge
to the same shape; same server, GPU vs 128-core CPU.

## "DOES JAX MATCH THE DATASET" (2026-06-06) — user: dataset is from C++, run it + check JAX matches
ATTEMPT to reproduce a dataset record (sample shape2/zigzag_000001: lv100 alpha5 N6 w10 rot0, 40x40cm, dataset
z-span 6.256mm) with the server zigzag C++ (~/psm_mpg/PSM2025/bin/shell, -sim bilayer_growth -growth_type zigzag),
using the record's DOCUMENTED params. Source IS on the server (src/libshell/ZigZagGrowth.hpp, MultiZigZagGrowth.hpp,
simulations/Sim_Bilayer_Growth.cpp) -- NOT in the public EW-PSM2025. RESULT: does NOT reproduce the record.
- res 0.02 (edge 19mm): nnz growth 0.7%, z-span 2.98mm. res 0.004 (63k verts, edge ~1.6mm, well-resolved): SAME
  0.7% coverage, z-span 2.40mm -> coverage is geometry, not resolution. profile center_peak -> compact CENTRAL blob.
- profile uniform (the default; I had wrongly guessed center_peak from run_zz), res 0.006: z-span 3.33mm,
  normalized z-field correlation to the dataset STL = +0.29 (a real match would be >0.9). Still wrong pattern+mag.
- The dataset's panel-spanning saddle vs my compact pattern => the generator used UNDOCUMENTED settings (zigzag
  placement/coverage, swell magnitude, likely the multi_zigzag auto-cover modes zigzag_{coverage,lv,N,rotation}_mode
  + a JSON config) NOT in the manifest. Guessing them is the rabbit hole the advisor flagged -> STOPPED.
THE CLEAN ANSWER (transitive equivalence): "does JAX match the dataset" REDUCES to "does JAX match the dataset's
SOLVER" -- and that is ALREADY ESTABLISHED. run_zz (a zigzag case made by THIS EXACT binary, ~/psm_mpg/PSM2025) was
matched by psm_fast to 0.06% Procrustes in goal-1; psm_fast loads the C++ growth field and minimizes the SAME
validated DCS energy, so for ANY record's growth field it reproduces the C++ (=dataset) shape to ~0.06%. What's
missing for a per-RECORD end-to-end demo is the growth-field INPUT (the dataset ships only final STLs). Two clean
unblocks from Jason: (a) the per-record growth exports (init_aform_bot/top .dat, as run_zz has), or (b) the exact
generation config/command for a few records. Either -> feed psm_fast the real input -> direct per-record check.
Figure: validate_out/cpp_vs_dataset.png (compact C++ blob vs the dataset's full saddle).

## ZIGZAG GROWTH PORTED TO JAX (2026-06-06) — psm_fast now takes zigzag params natively, no C++
User asked to port ZigZagGrowth.hpp so psm_fast takes (N, lv, alpha, w, rotation, gtop, ...) directly. Read the
full C++ chain (the source IS on the server, ~/psm_mpg/PSM2025/src): ZigZagGrowth.hpp buildZigZagStrips (centered
polyline: N_incl=N-2 inclined strips, vertical span Lv, horiz step p=Lv*tan(alpha), width W=N_incl*p -> for the
dataset record N6/lv100/a5 that's a NARROW 35mm x 100mm band, explaining the earlier "compact" result) + apply
(paint faces whose centroid, mapped to the zigzag frame via -offset then -rotation, is within w/2 of a strip;
LAST strip wins; optional center_peak profile on gtop) + GrowthHelper::computeAbarsOrthoGrowth (per-face
a_ij = (e_i.dir_p)(e_j.dir_p)(1+rate_p)^2 + (e_i.dir_o)(e_j.dir_o)(1+rate_o)^2, C++ edge basis e1=v2-v1,e2=v0-v2)
+ the bilayer wiring (use_direct_ortho=false for zigzag: rate_p=rate*(1+ortho), rate_o=rate*(1-ortho); a_top from
growthRates_t, a_bot from growthRates_b). For ortho=0 (the dataset) this is isotropic (1+g)^2 scaling of painted
faces; gbot=0 -> a_bot unchanged, gtop>0 -> a_top grown => the bilayer asymmetry that bends.
PORT: zigzag_growth.py (numpy, returns C++-basis or psm-basis aforms). VALIDATION (validate_zigzag_port.py, on
run_zz mesh + its argumentparser.log params): a_bot/a_top match the C++ init_aform to max|diff| 2.7e-20 = rel
5e-16 (machine precision); active-band faces 913 vs 913, IoU 1.0000 => FAITHFUL. END-TO-END (run_zigzag.py, native
params -> growth -> from-flat solve on run_zz mesh, 80k it 52s GPU): amp 8.46mm vs C++ 8.42mm, Procrustes vs C++
final_Xc = 0.023%. So psm_fast reproduces the C++ zigzag shape from params with NO C++ run.
DELIVERABLES: zigzag_growth.py, run_zigzag.py, validate_zigzag_port.py; README updated. Vendored deps also synced
to the server ~/simcode/psm_fast (now standalone there too). UNBLOCKS the dataset per-record check: the geometry
is native; reproducing a record now only needs calibrating its one gtop/swell to the STL (all in-JAX).
NOTE: the painting (which faces) is non-smooth in the geometry params (lv/alpha/w move strips -> discrete face
membership); it IS differentiable w.r.t. the deposited rate magnitudes (gtop) for a fixed toolpath -> gtop-inverse
design works; lv/alpha/rotation inverse needs a smoothed deposit or FD.

## DATASET RECORD REPRODUCED (2026-06-06) — CORRECTS the earlier "can't reproduce" finding
Ran the native zigzag + gtop calibration on dataset record shape2/zigzag_000001 (N6, lv100, alpha5, w10, rot0,
40x40cm; dataset z-span 6.256mm). dataset_record_match.py: procedural 40cm mesh + native zigzag growth + from-flat
solve, sweeping gtop. CALIBRATED match: **gtop=0.0024 -> z-span 6.196mm vs dataset 6.256mm (1.0% off), z-field
|corr|=0.976** (gtop=0.004 had given 8.5mm/0.970; bracket 0.0024-0.0036 nailed the magnitude). The native zigzag
REPRODUCES the record's saddle -- pattern (corr 0.98) AND magnitude (1%) -- with one calibrated swell, no C++.
Figure validate_out/dataset_match.png. Residual ~2-3% = mesh-aliasing (w=10mm=2.3 edges at nx=110) + exact
profile/offset (used uniform/offset0).

## MULTI-RECORD PREDICTIVITY TEST (2026-06-07) — dataset_records_sweep.py, 6 records at FIXED gtop=0.0024
Ran 6 diverse records (each: own panel + native zigzag params + from-flat solve, SAME gtop) vs their STLs:
  shape2/zz1 lv100 w10 rot0  40x40 : ds 6.26 mine 6.09 ratio 0.97 corr 0.981
  shape2/zz6 lv200 w10 rot0  40x40 : ds 19.16 mine 14.19 ratio 0.74 corr 0.999
  shape1/zz1 lv100 w6  rot0  25x30 : ds 7.22 mine 5.01 ratio 0.69 corr 0.925
  shape3/zz3 lv140 w10 rot0  30x25 : ds 10.20 mine 10.10 ratio 0.99 corr 0.999
  shape8/zz3 lv100 w10 rot30 36x36 : ds 6.49 mine 6.17 ratio 0.95 corr 0.993
  shape9/zz1 lv100 w10 rot60 40x20 : ds 9.92 mine 7.82 ratio 0.79 corr 0.998
SUMMARY: |corr| mean 0.983 (min 0.925); z-span ratio mean 0.86 (range 0.69-0.99). Figure dataset_records.png.
TWO-SIDED VERDICT:
- SHAPE is PREDICTIVE with ONE fixed swell: corr 0.98 mean across lv 100-200, w 6&10, rotation 0/30/60, square
  + rect panels. The rotation path (ported Rinv) is validated (rot30 0.993, rot60 0.998). => the native zigzag +
  DCS physics captures the dataset's forming geometry/shape, universally, no C++.
- MAGNITUDE is NOT a single global swell: ratio matches (~1.0) near the calibration point (lv100-140/w10/low-rot)
  but UNDERSHOOTS for outliers (lv200 0.74, w6 0.69, rot60+2:1 0.79). So the dataset's effective swell SCALES with
  the toolpath (longer/wider-spaced/rotated zigzags deposit effectively MORE) -> a per-toolpath calibration, likely
  a 1-2 param swell law gtop=f(lv,w,coverage) fittable from the STLs. Sharpens the beta/swell caveat: not first-
  principles AND not globally constant -> but the SHAPE is captured. (Note corr 0.999 at ratio 0.74 for lv200 =
  shape exactly right, only amplitude scaled.)
CAVEAT (don't over-attribute the magnitude gap to swell-scaling alone): also candidate causes -- mesh-ALIASING
for w6 (only ~2.5 edges across the strip at this res -> under-deposits, the ~10% T5 aliasing effect, worse for
small w) and possible UNDER-CONVERGENCE for lv200 (19mm, the biggest buckle, at 50k iters). The corr=0.999 there
argues the mode is fully grown (not under-converged), but a finer mesh + more iters should be run before concluding
"swell scales with toolpath." The ROBUST result is the SHAPE (corr 0.98 mean). NEXT: refine mesh/iters to isolate,
then fit a swell law on a handful and test magnitude across the set. This CORRECTS the earlier finding ("the dataset can't be reproduced
from documented params", corr 0.14-0.29): that was the C++ runs failing for THREE fixable reasons -- (1) too-coarse
res under-resolving the w=10mm strips, (2) sub-buckling swell (gtop 0.003 gave a local bump, not the global saddle),
(3) I used the wrong profile (center_peak) + didn't sweep gtop. With the native port + adequate gtop, the documented
params DO reproduce the record. So the dataset IS reproducible in psm_fast natively; the only free knob is the swell
gtop (~0.003), which the manifest omits but is calibratable to one STL.

## GOAL-2 VALIDATION (2026-06-04) — validate_goal2.py, 5/5 PASS at nx=40 (1681 verts), 328s on Blackwell GPU
Scope: PI chose "primary + self-consistency"; volume "measure-first". Plan reframed after the finding that the
per-pass strain magnitude s=beta*(p/Y_eff)*(contact_a/h)*w is set by the CALIBRATION knob beta (english_wheel.py
L133-136) -> absolute deflection is a calibrated INPUT, not a prediction; Genesis MPM is qualitative-only
(genesis/GENESIS_BENCHMARK_STATUS.md: 1mm dome scatters >3x). So "validate" = everything DOWNSTREAM of the
deposited strain is correct + convergence-sound + discretization-clean. agy + advisor reviewed the plan first.
- T1 CONVERGENCE (advisor's elevated #1): loose(reltol1e-4) vs tight(1e-6) per-pass amplitude max 0.08%;
  cold-start final pass vs warm-start = 9.7e-7. => the reltol stop is NOT a biasing plateau; the warm-start
  chain does NOT compound under-convergence. (This was the one failure mode nothing else in the ladder caught.)
- T2 STRAIN->CURVATURE (the spine, kernel->metric->energy->shape): kappa_sim 5.1958 vs exact rest curvature
  5.1983 = 0.048% (nit 40366, gnorm 5e-14, fully converged). Closed form (3/2)s(1-a)/h = 5.213 (0.3%) ->
  CONFIRMS the (3/2) prefactor; agy's (3/4) is a factor 2 low (advisor-caught). kappa*h=0.0052<<1.5.
- T3 PULLBACK: (a) frame-indifference on a PRE-CURVED sheet -> rest metric invariant to 1.8e-17 under rigid
  rotation. BUT advisor caught this is algebraically Q-invariant for ANY F_el (Q cancels in F_el^-1 d_cur) and
  the cylinder is isometric (F_el=pure rotation) -> it proves "no world-frame leak", NOT stretch-handling. So
  ADDED (b) a STRETCH-pullback test: genuinely stretched current config (F_el=diag(1.25,1,1)), roll the 45deg
  diagonal, kernel's d_rest vs analytic F_el^-1 d_cur = 0.00 deg error. Both pass -> pullback rotation- AND
  stretch-correct. (flat passes have F_el=I and test neither; this is the genuinely-new code, agy's best catch.)
- T3 det(F_p) VOLUME DRIFT (measure-first answer): max 1.0173 = +1.7% after 6 passes (det~1+eps, eps_max=0.017).
  F_inc=I+s*ddT has det=1+s (non-isochoric). MEASURED error is ~1.7%, FAR from agy's 21% worst case (advisor
  predicted localized => small). **DECISION (PI, 2026-06-04): DOCUMENT-ONLY, no model change.** Error scaling:
  a +1.7% in-plane volume error corresponds to ~1.7% un-modeled thinning; since bending stiffness D ~ h^3 that
  is ~5% in D in the worst case, but the bend curvature is set by the metric ASYMMETRY (a_bot-a_top) and is far
  less sensitive than the common volume inflation, so the shape error is well below 1.7%. Revisit with a thinning
  law (h<-h/sqrt(det), contraction into thickness for a wheel on a wide sheet) ONLY IF more passes / higher
  strain push the drift up materially. Not auto-fixed; decision logged.
- T4 COMPOSITION: coaxial split with matched total stretch -> identical metric 5e-16 (path-indep, machine prec);
  non-coaxial order -> 4.6e-4 (path-DEPENDENT, 12 orders above floor) = correct multiplicative F_p bookkeeping.
- T5 MESH-ALIASING (refined after advisor caught the uniform-field test does NOT exercise agy's concern):
  * UNIFORM field (sigma=5L): curvature spread 0.026% at 0/30/45 deg -> the ENERGY discretization is
    rotation-isotropic. Clean, but a milder property than agy's (a uniform field has no band edge to staircase).
  * LOCALIZED band (sigma=4*mean_edge, the actual forming regime): FIRST attempt gave 27% deposit spread, but
    that was CONFOUNDED -- a fixed-length path on a SQUARE sheet makes a 45deg band geometrically longer
    (diagonal ~sqrt2 x axis); deposit ratio 1.32 ~ length ratio 1.41. Re-ran with a SHORT INTERIOR band
    (length 0.2L + envelope fully inside the sheet, same geometry at every angle) -> clean aliasing number =
    ~9.7% deposit content spread, ~11% fold-amplitude spread at nx=40. So there IS a REAL but MODEST ~10%
    orientation-dependent aliasing of localized passes at sigma=4*edge (the width the multipass demo uses).
    NOT the 52%/27% scares (those were resolution + band-length confounds), but not negligible. Mitigation:
    widen sigma (>= ~8*edge) or refine mesh relative to contact width. CAVEAT on goal-2 localized-pass results.
- DELIVERABLES: validate_goal2.py (5 tests), validate_viz.py, validate_out/{report.json,validate_goal2.png}.
- HONEST GAP (unchanged): absolute per-pass deflection = beta calibration -> needs lab data or converged contact
  model. Data-free deliverable is the falsifiable scaling predictions (kappa~1/h^2, deflection~p) for experiment.
