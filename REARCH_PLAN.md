# PSM solver re-architecture — forward plan (deep reflection, 2026-06-04)

Goals, in the user's priority order:
1. **10× faster + more robust** than the C++ reference. (most important)
2. **Start from a non-flat geometry**, carrying strain from the previous pass and adding new
   eigenstrains along the new toolpath — i.e. multi-pass incremental forming with reasonable physics.
   (most important)
3. **Differentiability for inverse problems.** (bonus)

"C++ `PSM2025` is the reference." Not constrained by what we've already built.

---

## The reframing: one bottleneck, one primitive, three goals

### The bottleneck is iteration COUNT, and it scales with mesh size
Measured: L-BFGS iterations 3213 pts → ~30k, 12625 pts → ~120k. **~4× DOF → ~4× iterations.**
That near-linear blowup is the textbook signature of an **unpreconditioned iterative solver on an
elliptic (shell) operator**. Two compounding causes:
- **Fixed bad scaling (mesh-independent):** membrane stiffness is O(h), bending is O(h³); for
  h=5e-4 that's a ~10⁷ magnitude split, plus the V-vs-φ DOFs live on different scales. The energy
  is badly conditioned *before* you even refine the mesh.
- **Elliptic mesh-dependence:** the condition number of the shell operator grows as the mesh refines,
  so iterations grow with DOF.

**What the GPU did and didn't do.** The JAX-GPU rewrite made each iteration ~3× faster (48 s vs
151 s on the full-res zigzag). It did **nothing** to the *number* of iterations — both the C++
HLBFGS and our JAX L-BFGS are the *same* gradient-only quasi-Newton method (verified: `Sim.hpp`
`minimizeEnergy` is pure HLBFGS, "LBFGS does not use the hessian"; the forward energy operators
assemble energy+gradient only, no Hessian). **The 10× lives in the iteration count, not the
hardware.** That requires mesh-independence, which means **preconditioning** — optionally with a
second-order (Newton) outer loop. Newton alone is *not* enough: matrix-free Newton-CG with an
unpreconditioned inner CG just relocates the condition number into the inner loop.

### All three goals reduce to one primitive: a *preconditioned equilibrium solve*
- **Goal 1** = make that solve fast + robust (preconditioner + optional Newton + amplitude continuation).
- **Goal 2** = call that solve in an outer multi-pass loop that carries plastic state `(V, φ, ā, b̄)`.
- **Goal 3** = differentiate that solve via the implicit function theorem on `∇E = 0`, which reuses
  the *same preconditioned Hessian solve* the Newton step uses.

Build the primitive once; all three goals draw on it. The preconditioner investment pays for goals 1 and 3 together.

### Two "most important" goals are orthogonal — run them in parallel
Goal 2 (incremental physics) ships on the **current** optimizer; it is **not** hostage to the goal-1
solver research. Caution against a tempting conflation: **continuation** (ramping growth within one
solve) is an *inner numerical device*; **multi-pass forming** is an *outer physical loop* over real
passes that updates stored plastic state. Same "warm-start + increment" shape, different loops.

---

## Stage 0 — The discriminating experiment (do FIRST; decides everything) — ~1–2 days
Cheapest lever first; one measurement tells us if 10× is reachable and on which hardware.

1. Take the **already-validated** `dcs_bilayer_energy.py` (matches C++ to 0.06%).
2. Add a **diagonal / Jacobi stiffness preconditioner**: rescale V vs φ DOFs (and membrane vs
   bending contributions) by inverse-sqrt of the stiffness diagonal. This directly attacks the
   fixed O(h)/O(h³) and V/φ scale disparity — likely a large, near-free win on *absolute* iterations.
3. Run preconditioned L-BFGS (or nonlinear-CG) on the **3k AND 12k** zigzag.
4. **The measurement that decides the project:** does iteration count drop *and go mesh-independent*
   (3k and 12k take comparable iters), or does it drop but still scale with DOF?
   - Mesh-independent → 10× is reachable cheaply; diagonal scaling was the dominant effect; done-ish.
   - Drops but still scales → the elliptic mesh-dependence remains; escalate to a **multilevel /
     operator preconditioner** (Stage 1b). Diagonal fixes the fixed bad-scaling, not the elliptic growth.
5. **Hardware falls out of the same run:** if preconditioned iterations collapse to hundreds, a CPU
   **sparse-direct LDLᵀ** Newton (indefinite-safe; plain Cholesky breaks on the near-buckling
   indefinite Hessian) may beat the GPU at these sizes; if it's still thousands of cheap matvecs,
   GPU matrix-free wins. **Prototype the optimizer, THEN commit substrate.** Don't let the validated
   JAX energy force a premature GPU commitment for goal 1.

Exit criterion: a plot of iterations-vs-DOF, preconditioned vs not, and a go/no-go on cheap 10×.

## Stage 1 — Lock the fast + robust solver (goal 1)
Pick the corrector based on Stage 0:
- **1a (if diagonal is enough):** preconditioned L-BFGS / nonlinear-CG. Simplest outer loop.
- **1b (if mesh-dependence remains):** matrix-free **Newton-CG** (autodiff Hessian-vector products,
  free in JAX) with the Stage-0 preconditioner as the *inner-CG* preconditioner; or a true recursive
  multigrid preconditioner. (Our existing coarse→fine is a 2-level *one-shot warm start*, weaker than
  recursive multigrid applied every iteration — not "multigrid done.")
- **1c (if CPU small-mesh wins):** CPU sparse-direct LDLᵀ Newton.
- **Robustness, all paths:** **amplitude continuation** — ramp growth 0→full, Newton-correct each
  step. The standard device for a near-buckling start; replaces the fragile from-flat+random-bump and
  removes the ~1% fp-determinism shape wobble.

Target: **10× over C++ HLBFGS on the full-res zigzag, converged to the same minimum** (≤0.1%
Procrustes, within the ~1% fp-determinism floor). **Framing: 10× is a target gated on the
preconditioner; 3× (GPU, already in hand) is the floor.**

## Stage 2 — Incremental / non-flat multi-pass forming (goal 2) — PARALLEL track
Runs on the current OR new solver; this is also the NU-1 research deliverable (a multi-pass
English-wheel process simulator with the toolpath as the interface).

- **State carried between passes (per face):** `(V, φ, ā_face, b̄_face)` = deformed config +
  accumulated rest first fundamental form (membrane plastic strain) + accumulated rest second
  fundamental form (bending plastic strain). The bilayer model already stores a rest curvature, so
  both eigenstrain channels exist.
- **Each pass:** toolpath model → plastic increment (Δā membrane, Δb̄ bending); compose onto stored
  rest forms; warm-start the equilibrium solve from the stored V; re-solve → springback to the new
  equilibrium. This *is* "non-flat start + accumulated strain + springback," with real physics.
- **Composition law — the physics decision (user asked for better suggestions):**
  - **Log-Euclidean** metric addition (`ā_new = exp(log ā_old + Δ)`) is SPD-safe and
    determinant-monotone — BUT **commutative**, so it cannot capture the path-order of *overlapping*
    passes.
  - **Multiplicative F_p composition** (finite-strain plastic deformation gradient) is
    **path-dependent / faithful** for overlapping passes.
  - **Recommendation:** multiplicative F_p as the default for the English wheel (passes overlap;
    order matters), with log-Euclidean as a fast SPD-safe fallback for non-overlapping schedules.
  - **Honest caveat to state:** toolpath→Δ is a *kinematic* approximation — the true plastic
    increment depends on current stress, not just the path. Fine for v1; flag it.
- **Guard rails:** enforce SPD **and** the inverse-theorem curvature bound `max|κ|·h < 3/2` as `b̄`
  accumulates, or aggressive multi-pass schedules diverge (solver fails / nonsense). Check at every pass.

## Stage 3 — Differentiable inverse (goal 3, bonus)
- Differentiate through the equilibrium via the **implicit function theorem** on `∇E = 0`:
  `dV*/dθ` from **one linear solve with the same preconditioned Hessian** as the Newton step — no
  backprop through 60k iterations. JAX `custom_vjp` / implicit-diff.
- Unlocks gradient-based **toolpath → target-shape inverse design**. Reuses the Stage-1 primitive
  entirely. (Note: the mpg C++ branch already has an *inverse-growth* operator, but L-BFGS-based, not
  autodiff — the JAX implicit-diff path is strictly more general.)

---

## Substrate recommendation (honest, deferred to Stage 0)
- **Do not pre-commit.** The Stage-0 measurement (preconditioned iteration count + size) decides
  CPU-sparse-direct vs GPU-matrix-free.
- **Keep C++ `PSM2025` as the validated reference oracle** regardless — don't discard it.
- **Likely outcome:** JAX for the new solver (validated energy already present; free Hessian-vector
  products; autodiff covers goal 3; GPU for large meshes), with an *honest CPU sparse-direct
  comparison at current sizes*. The substrate follows the measurement, not vice versa.

## Risk register
| Risk | Severity | Mitigation |
|---|---|---|
| **Preconditioner is the gating risk** (diagonal may not give mesh-independence) | High | Stage 0 measures it directly before any build; escalate diagonal→multilevel only if needed |
| 10× not reached | Med | 3× (GPU) is the floor; report honestly; the target is gated, not promised |
| Matrix-free Newton-CG inner loop itself mesh-dependent | Med | needs the *same* preconditioner — that's why Stage 0 comes first |
| Multi-pass divergence (b̄ accumulation) | Med | enforce SPD + `max|κ|·h < 3/2` each pass |
| Path-order physics wrong (commutative composition) | Med | multiplicative F_p default; state kinematic-approx caveat |
| Premature substrate commit | Low | deferred to Stage 0 by construction |

## Sequencing
- **Stage 0 now** (gates goal 1; ~1–2 days; cheap; high-information).
- **Stage 2 in parallel** (goal 2; ships on the current solver; the research deliverable; not blocked by Stage 0).
- **Stage 1** after Stage 0 picks the corrector.
- **Stage 3** last (bonus; reuses Stage-1 Hessian primitive).

---

## v2 reconciliation — adversarial review (agy + advisor), 2026-06-04
Verdicts recorded per the critic-not-oracle workflow. **Proposed revisions below pending PI sign-off.**

**ACCEPT — diagonal preconditioning is provably weak for the bending operator.** Both critics agree:
the bending operator is ~4th-order, κ ~ O(h⁻⁴); on a quasi-uniform mesh the stiffness diagonal is
~uniform (≈ cI), so Jacobi leaves κ essentially unchanged. Diagonal fixes only the *fixed* unit
mismatch (V-metres vs φ-radians, membrane-O(t) vs bending-O(t³)) — a constant-factor win, NOT
mesh-independence. → **Revise Stage 0:** keep diagonal as the cheap first probe, but the mesh-independent
lever is an **operator preconditioner** — a linearized flat-config shell stiffness (membrane+bending)
applied in the inner solve, via sparse-direct or a multigrid V-cycle. Stage 0 measures iterations-vs-DOF
for {baseline, +Wolfe, +diagonal, +mode-imperfection, +operator-precond} × {3k, 12k} to *isolate the cause*.

**ACCEPT (code-confirmed) — strong-Wolfe line search is a cheap, real lever.** `ondevice_lbfgs.py:11,85`
uses backtracking-Armijo and *skips the (s,y) update* when `y·s ≤ 1e-8·‖s‖‖y‖`. Armijo doesn't enforce
the Wolfe curvature condition, so bad-curvature steps starve the L-BFGS history and inflate iterations.
→ **Add a strong-Wolfe (or Moré–Thuente) line search to Stage 0** — likely the single cheapest iteration cut.

**ACCEPT — the from-flat blowup is partly a landscape/gauge issue, not purely elliptic.** The geometric
dihedral is singular at exactly flat (n_a=n_b ⇒ ‖n_a−n_b‖=0, non-differentiable norm); the random z-bump
we use is *not aligned* with the buckling mode, so early iterations waste effort, and the φ-director has a
near-null direction when bending≈0. → **Replace the random bump with mode-aligned imperfection injection:**
compute the lowest eigenvector of the flat-state stiffness and seed `V = V_flat + ε·ψ₁`. *Caveat (my
synthesis, not agy's):* the DOF-*scaling* (3k→30k, 12k→120k) is still the elliptic signature — a pure
startup/landscape cost would not scale ~linearly with DOF. So both causes are real: imperfection+Wolfe cut
the large *constant*; the operator preconditioner cuts the *mesh-dependence*. Stage 0's matrix separates them.

**ACCEPT — buckling is a (possibly imperfect) bifurcation; plain CG is unsafe.** Near the critical load the
Hessian is singular/indefinite; plain CG breaks. → **Use an indefinite-safe inner solver** (Steihaug
trust-region CG with negative-curvature handling, or MINRES) and **arc-length (Riks) continuation** if
amplitude/load control stalls at a limit point. *Nuance:* our growth fields are *patterned* (asymmetric),
so this is likely an *imperfect* (smoother) bifurcation, not a clean symmetric pitchfork — mode-aligned
imperfection + indefinite-safe Newton covers both.

**ACCEPT (real error I made) — `b̄` cannot be composed multiplicatively/log-Euclidean.** The second
fundamental form is *indefinite* (saddle ⇒ opposite-sign curvatures; flat ⇒ b̄=0 ⇒ log undefined). My
Stage-2 "accumulate ā,b̄ via log-Euclidean/F_p" was wrong for b̄. **Better fix than agy's additive-b̄,
grounded in the model itself:** the bilayer stores **two per-layer rest metrics** `a_r,1/2 = a_c ± (2h/3)b_c`,
**both SPD** (that SPD requirement IS the `max|κ|·h < 3/2` bound already in the guard rails). So accumulate
**the two per-layer SPD metrics** (each composable via a per-face, per-layer plastic `F_p`; store F_p, not
just the symmetric metric, to keep path-order for overlapping passes), and *derive* (a_c, b_c). b̄
indefiniteness never arises — b̄ = 3(a_r1−a_r2)/(4h) is a difference of SPD metrics, computed, never log'd.
→ **Revise Stage-2 state to `(V, φ, F_p^bot, F_p^top)` per face**; this is also exactly how the C++ stores rest config.

**REJECT (primary source overrides) — do NOT add a Gauss–Codazzi compatibility projection.** agy warns that
independently incremented (ā,b̄) are generically incompatible → "frustrated" shell. True geometrically, but
**incompatible rest metrics are the entire premise of the van Rees growth model** — prescribed growth is
deliberately non-embeddable and the elastic energy minimum *is* the residual-stress state. Projecting onto
compatible pairs would erase the physics we want. The valid residue of agy's concern is *robustness*:
over-aggressive accumulation grows residual stress / non-convexity → handled by per-pass step control + the
SPD/curvature bound, NOT by projection. (Documented conflict; revisit only if multi-pass divergence is
traced to compatibility specifically.)

**ACCEPT (framing) — state the floor prominently.** With the *current* L-BFGS, 10× is unrealistic and
mesh-dependent (agy's table: GPU loses on the 1.7k strip and 3.2k coarse; wins 3.1× only on the 12.6k
zigzag). The plan's whole bet is that the *optimizer changes* (preconditioned Newton ⇒ iteration count
collapses), which is what could reach 10× — independent of GPU. **Final framing: 3× (GPU+continuation,
in hand) is the floor; 10× is a target gated on the operator preconditioner delivering mesh-independence;
on small meshes the CPU C++ may stay fastest regardless — there the win is robustness/non-flat/differentiability,
not raw speed.**
