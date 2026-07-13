# Why the PSM thin-shell forming solver is slow — and what would actually speed it up

**Putong Kang / HAMMER T110, 2026-06-04.** A diagnostic of the PSM2025 forming solver (C++ HLBFGS and
the `psm_fast` JAX-GPU rewrite), establishing where the runtime actually goes. The headline: the cost
is set by the thin-shell membrane/bending stiffness ratio **κ ≈ 1/t²**, *not* by mesh refinement —
which redirects any future fast-solver effort away from the multigrid/operator-preconditioner approach
one would reach for by default.

## Setup
The solver minimizes the two-layer Discrete Cosserat Shell energy `E(V, φ)` over vertex positions `V`
and edge-director DOFs `φ`, taking a flat plate to a buckled shape under a prescribed growth (eigenstrain)
field. Test case: the bilayer "zigzag", thickness `t = 5×10⁻⁴`, at two resolutions (3213 and 12625
vertices → 19051 and 75299 DOF). **Both** the C++ reference (HLBFGS) and the JAX rewrite use the *same*
gradient-only quasi-Newton optimizer (verified in `Sim.hpp`; the forward energy operators assemble
energy + gradient only, no Hessian). The JAX rewrite reproduces the C++ shape to 0.06% Procrustes.

## Measurements (matrix-free; exact Hessian-vector products via autodiff)
1. **Iterations scale sub-linearly with DOF:** L-BFGS to energy-convergence takes 47.7k iters at
   19k DOF → 122k at 75k DOF — i.e. `iters ~ DOF^0.69`.
2. **The condition number at the solution is mesh-INDEPENDENT.** Linearizing at the smooth solution
   (the flat state is a coordinate singularity for the dihedral angle and unusable), Lanczos on the
   autodiff Hessian gives κ = 2.6×10⁶ (19k DOF) → 4.1×10⁶ (75k DOF) — `κ ~ DOF^0.32`. λ_max is
   essentially identical across the 4× refinement.
3. **κ ≈ 1/t².** With `t = 5×10⁻⁴`, `1/t² = 4×10⁶` — matching the measured κ. The soft modes
   (eigenvalue ~10⁻⁹) are the director / bending DOFs. This is the classic thin-shell
   membrane-`O(t)` / bending-`O(t³)` stiffness disparity: a fixed *material/thickness* property,
   independent of the mesh.
4. **L-BFGS underperforms its own ideal rate ~24×** — √κ ≈ 1600 vs the observed ~48k — because the
   scalar (γ) initial-Hessian scaling in L-BFGS cannot equilibrate a `V`-vs-`φ` *block* disparity.

## Implications (what does and doesn't help)
- **The O(h⁻⁴) elliptic / geometric-multigrid framing is wrong here.** There is no strong
  mesh-dependence to fix; a mesh-independent preconditioner solves a problem the solver doesn't have.
- **Diagonal / scalar block-φ preconditioning doesn't help** (measured: no iteration reduction). The
  φ-softness is a *coupled near-null subspace*, not a clean diagonal rescale.
- **The Newton inner solve is cheap and mesh-independent near a solution:** MINRES solves
  `H·δx = −g` in ~40 iterations, independent of mesh (43 @ 19k DOF, 38 @ 75k DOF). CG fails — it
  chokes on the indefinite / near-null soft-φ space; MINRES handles it. The huge κ does **not** bite,
  because the gradient RHS carries little weight in the soft modes (a clustering effect κ mispredicts).
- **But the dominant cost is global, not local.** The runtime is spent *growing the buckling amplitude
  from flat* (0 → 8.4 mm) along the soft mode, through a landscape that is **indefinite at flat**
  (plain Newton steps toward the saddle — refuses to buckle) and **positive-definite but soft once
  buckling** (the soft-mode Newton step overshoots the strongly-nonlinear post-buckling energy; the
  line search caps it). A *local* Newton polish does not accelerate this. Both L-BFGS and C++ HLBFGS
  pay it — it is intrinsic to following a soft buckling path, not an artifact of the optimizer choice.

## What would actually speed it up
1. **Mesh-independent inner solves with MINRES** (not CG, not multigrid) — confirmed cheap.
2. **Attack the global buckling-amplitude growth, not the local optimizer:** multilevel continuation
   (resolve the buckle at the *coarsest* mesh, prolongate, then Newton-polish up the hierarchy) and/or
   arc-length predictor-corrector continuation with negative-curvature handling at the flat branch.
   This is where a second-order method can win; a better single-level local optimizer cannot.
3. **Hardware is secondary.** Going GPU-native sped each iteration ~3× but left the iteration *count*
   untouched. The banked result today is GPU + coarse→fine continuation = **3.1× over C++ HLBFGS** at
   matched 0.06% accuracy (full-res zigzag). A true 10× requires (2), which is buckling-continuation
   numerics, not preconditioning.

## One-line takeaway
The PSM solver is slow because thin shells are ill-conditioned by `1/t²` and buckling-from-flat is a
soft-mode continuation problem — *not* because of mesh refinement. Speed comes from MINRES inner solves
plus multilevel/arc-length continuation of the buckling, not from the mesh-oriented preconditioners the
condition-number-vs-mesh intuition would suggest.
