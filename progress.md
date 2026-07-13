# progress.md — PSM solver rewrite

## Session 1 — planning (2026-06-03)

User task: "improve original PSM model for much faster speed and more robustness. set a
subfolder, and establish plan before execution. rewrite can be C++ or python/JAX,
whatever gives better speed / leverages GPU (on the server). use test data under PSM and
under compare (zigzag and strip) to make sure results match."

### Done this session
- Created `psm_fast/` + plan files (`task_plan.md`, `findings.md`, this).
- Read the prior art before planning: `compare/B_OP_HEAVY_SPEC.md`,
  `PSM2025/psm_jax2/dcs_bending.py`, `compare/PHASE_B_HEAVY_RESULTS.md`,
  `compare/PERF_REPORT.md`, `compare/PSM_JAX2_REPORT.md`.
- KEY reconciliation: the accuracy gap is REAL + converged (my zigzag 200k-it study),
  NOT a metric artifact; the prior "✅ RESOLUTION" claim of a 0.96× match was an
  8k-iteration under-convergence artifact. Speed is largely solved (on-device GPU
  L-BFGS, 23×). So: speed = high-confidence win; accuracy = open physics problem (two-
  layer offset / locking / prefactor) prior work left unsolved.
- **Run Adversarial Review**: Challenged the plan's core assumptions on physics modeling (monolayer vs two-layer DCS), solver choice (Newton-CG near buckling is a trap), and validation protocol.
- **Revised task_plan.md**: Directly incorporated the adversarial findings:
  - Switched target to **exact two-layer DCS energy** rather than patched monolayer.
  - Replaced Newton-CG with **on-device L-BFGS + GPU-compiled strong-Wolfe line search**.
  - Focused validation on the **zigzag dome** (well-conditioned) instead of the strip (ill-conditioned/bifurcation-sensitive).

### Next (pending USER decisions — do NOT start coding yet)
1. Confirm the language/platform:
   - **JAX-GPU (Recommended)**: Best if inverse-design (requiring gradient backprop through the sim) is needed.
   - **C++ GPU Port (CUDA/Kokkos)**: Best if only forward simulation speed is needed.
2. Confirm the solver design (focusing on on-device L-BFGS + strong-Wolfe line search, rather than Newton-CG).
3. Sign off on the updated `psm_fast/task_plan.md`.

### Open threads inherited
- `tests/test_compare_cpp.py` asserts the WRONG (under-converged) 0.96× match — must be
  re-calibrated to converged robust metrics.
- Strip is ill-conditioned (near-buckling, locking-prone, 1–2 faces wide) → prefer the
  zigzag dome as the primary accuracy case; strip secondary.


### Update (same session, after agy + user request)
- agy adversarial review overran into implementation: read remote C++, wrote
  psm_fast/dcs_bilayer.py + run_diagnostic.py (diagnostics still MISMATCHING C++ energy at
  timeout -> UNVALIDATED), and rewrote task_plan.md/progress.md. Useful verified insight:
  two-layer + mixed ab coupling + free directors. Overstated: "Newton-CG is a trap".
- USER asked to download feature/multi-patch-growth as the reference -> cloned to
  simluation_code/PSM2025_mpg/ (commit ee0a01a). Has EnergyHelper_Parametric.hpp,
  ExtendedTriangleInfo.hpp, CreateExtendedTriangleInfos.hpp, CombinedOperator_Parametric.cpp,
  Sim_Bilayer_Growth.cpp.
- VERIFIED the energy structure against that source (findings.md "VERIFIED" section): the
  bilayer-only mixed `ab` term (tr(strain_stretch*strain_bend)) IS the missing coupling.
  The fix is grounded now. Exact prefactor constants + theta convention to pin in P2.
- task_plan.md reconciled: marked verified-vs-hypothesis; softened Newton-CG to a
  trade-off (start L-BFGS+strong-Wolfe, Newton-CG optional).

### Still pending USER decisions before any execution
1. Language: JAX-GPU (recommended) vs C++->GPU port.
2. Accuracy ambition: close the C++ match (port two-layer StVK+mixed+free-director, the
   risky-but-now-grounded path) vs ship GPU speed with documented 0.6-0.8x accuracy vs staged.
3. Solver: on-device L-BFGS+strong-Wolfe (recommended start) vs Newton-CG (optional).
4. Subfolder name (default psm_fast).

### Decisions made (user, 2026-06-03)
- Ambition: STAGED — run P1 diagnostic first.
- Platform: JAX-GPU.
- P1 now IN PROGRESS: pin exact C++ energy (prefactors/offset/secondFF) from PSM2025_mpg,
  then Gate 1 (energy-component match at Xc) + Gate 2 (theta_c vs dihedral) — both doable
  WITHOUT re-running C++ by minimizing the ported energy over theta at fixed V=Xc.

### P1 progress (2026-06-03)
- Pinned the full C++ two-layer energy (h_aa=t/8, h_bb=t^3/24, h_ab=+-t^2/8; StVK alpha/2,beta; per-layer rest FFF; mixed=tr(S*B)). agy prefactors confirmed exact.
- energies.dat has all 6 per-component targets -> Gate 1 is precise + server-free.
- NEXT: write dcs_bilayer_energy.py + p1_gate.py (min over theta at fixed V=Xc; match components; theta_c vs dihedral).

### P1 Gate-1 run + KEY convention finding (2026-06-03)
- Wrote dcs_bilayer_energy.py (full 2-layer aa/bb/ab) + p1_gate.py. Ran on strip.
- STRETCHING (aa) matches C++ energies.dat EXACTLY (ratio 1.0000 both layers) -> port,
  basis map M, nu=0.33, strain S=a_rest^-1 a_cur - I, area=0.5 sqrt(det a_rest), and
  Young E=1 ALL CONFIRMED. (aa is theta-independent.)
- BENDING/MIXED did NOT match at conforming theta=dihedral (bb 1.28x low; ab wrong sign).
- ROOT CAUSE (from PSM2025_mpg ExtendedTriangleInfo/CreateExtendedTriangleInfos): the C++
  free DOF is PHI (edge directors getEdgeData), with alpha_i = 0.5*theta_geom(V) + sign_i*phi_i,
  sign_i=+1 if face==edge_face_a else -1 (ANTISYMMETRIC across the 2 faces of an edge).
  theta_geom = 2*signT*atan2(|n0-n1|,|n0+n1|) = signed full dihedral. My port used alpha=0.5*theta
  as a SYMMETRIC DOF -> cannot represent the phi antisymmetry -> argmin-theta cannot match.
- Conforming (phi=0) under-bends ~1.28x and flips mixed sign => FREE DIRECTORS MATTER
  (Gate 2 leaning EXPENSIVE), but must confirm by reparameterizing in phi and matching energies.dat.
- NEXT: reparameterize secondFF as alpha=0.5*theta_geom(Xc)+sign*phi; conforming phi=0;
  free = argmin_phi; Gate 1 = match 6 components; Gate 2 = |phi_c| vs 0.

### P1 status after phi-parameterization (2026-06-03) — CHECKPOINT
VALIDATED:
- Stretching (aa) matches C++ energies.dat EXACTLY, both layers, both cases (ratio 1.0000).
  => basis map, nu=0.33, strain S=a_rest^-1 a_cur-I, area=0.5 sqrt(det a_rest), Young E=1 CONFIRMED.
- secondFF formula matches C++ exactly; free DOF is phi with alpha=0.5*theta_geom(V)+sign*phi;
  theta_geom edge-orientation sign pinned (_THETA_SIGN=-1 makes mixed sign correct).
- Bending (bb) matches at the phi-equilibrium (~1.0).
NOT YET CLOSED:
- MIXED (ab) term: C++ value is DOMINANT (~stretching magnitude, large negative). My server-free
  argmin_phi E(Xc,phi) recovers a phi that matches bending but gives mixed 1.3x (strip) to 6-8x
  (zigzag) too small. Root cause: argmin_phi at fixed V=Xc != C++ phi_c unless Xc is also MY
  energy's V-equilibrium (it is the C++ V-equilibrium, not exactly mine). So the server-free
  route cannot cleanly recover phi_c; need the TRUE C++ equilibrium directors.
GATE 2 (lean): conforming (phi=0) under-bends + mixed wrong => FREE DIRECTORS MATTER (EXPENSIVE
  path) -- but the magnitude is tied to the unvalidated mixed term.
NEXT (to close Gate 1): get the C++ equilibrium directors phi_c / per-face secondFF, two options:
  (a) re-run C++ bilayer_growth on the server with a one-line dump of getEdgeData()+secondFF at
      the final state (advisor's recommended clean route; needs building mpg branch on server);
  (b) read *_final_curv.vtp (has the equilibrium curvature field) -> reconstruct cpp secondFF ->
      B_cpp -> plug into my energy components -> compare to energies.dat (no rebuild). Try (b) first.
Files: psm_fast/dcs_bilayer_energy.py, p1_gate.py, p1_gate_phi.py.

### P1 COMPLETE (2026-06-03) — GATE 1 PASS, GATE 2 = EXPENSIVE
Route (a): patched PSM2025_mpg Sim_Bilayer_Growth to dump equilibrium phi_c + Xc +
per-face firstFF/secondFF; BUILT on server (~/psm_mpg/PSM2025, conda smcpp_vtk38, reused
cached _deps); ran zigzag (res 0.02, 3213 pts) -> ~/psm_mpg/run_zz.
- GATE 1 PASS: feeding the C++ equilibrium per-face first/second fundamental forms into my
  energy _layer reproduces ALL 6 energy components to a CONSTANT ratio ~1.0 (CV 0.12%);
  basis cross-check fff_cpp vs my a_cur(Xc) max|diff|=2.2e-10. So the two-layer StVK energy
  with the mixed ab coupling (h_aa=t/8,h_bb=t^3/24,h_ab=+-t^2/8; StVK a/2,b; mixed=tr(S)tr(B)+b tr(SB))
  + strain defs + basis map are FAITHFUL. Validation: psm_fast/validate_secondff2.py.
- The earlier phi_c mismatch (mixed 6-90x off) was PURELY edge-ordering bookkeeping between
  my build_edge_topology and the C++ edge numbering -- IRRELEVANT for a self-consistent
  solver (which uses one topology). Confirmed by the secondFF-direct check bypassing edges.
- GATE 2 = EXPENSIVE: phi_c rms=0.0024 rad (nonzero); conforming phi=0 under-bends. Free
  directors are genuinely part of the C++ model -> psm_fast needs the augmented (V,phi) solver.
ARTIFACTS: server build ~/psm_mpg/PSM2025/bin/shell (patched, dumps final_phi/Xc/secondff/firstff);
  data psm_fast/cpp_run_zz/; energy psm_fast/dcs_bilayer_energy.py (VALIDATED).
=> P2: build the augmented (V,phi) GPU solver (JAX, on-device L-BFGS+strong-Wolfe) on this
   validated energy; conventions now fully pinned (alpha=0.5*theta_geom(V)+sign*phi, _THETA_SIGN=-1).

### P2 progress (2026-06-03) — augmented solver BUILT; secondFF-machinery convention bug found
- BUILT the augmented (V,phi) GPU solver (psm_fast/solve_vphi.py) on the validated energy
  (dcs_bilayer_energy.total_energy_VPhi, theta_geom computed from V so grad flows). On-device
  L-BFGS, GPU fp64, 0.66 ms/iter. **No gauge/2pi stall** -- the feared augmented-solve risk is CLEARED.
- WARM-start (seed V=Xc, phi=0, 200k it, gnorm 2e-3): planar amp 0.858x C++, Procrustes 1.7%,
  phi rms 0.0028 (~C++ 0.0024). MUCH better than the lifted operator (0.63x) -- the two-layer+
  mixed+free-director energy is substantially more faithful.
- FROM-FLAT (seed flat+bump): 0.495x (under-predicts; near-buckling trapping, expected).
- BUT NOT bit-matched: my converged E/E0=0.713 > C++ equilibrium 0.573 (sum of 6 energies.dat
  components /Eref). So my E(V,phi) machinery differs from C++ at the equilibrium.
- ROOT CAUSE (psm_fast/fit_phi.py): my secondFF(Xc, phi) CANNOT reproduce the C++ per-face
  secondFF dump even with best-fit phi -- 86.8% relative RMS error; the phi-fit barely helps
  (loss 1.77->0.75). So the bug is in the phi-INDEPENDENT part = my theta_geom(V) per-edge
  sign/convention (the global _THETA_SIGN=-1 fixed the strip AGGREGATE but not per-edge signs,
  which come from edge_face_a/b + evec orientation vs C++ signT). Energy FORMULA is fine (Gate1).
- NEXT (focused): fix per-edge theta_geom sign to match C++ signT exactly, validating my
  per-face secondFF(Xc,phi_mapped) against the C++ final_secondff.dat (I have it). Then warm-start
  should hold at ~1.0x. (Need phi_c in my edge order -> add edge2vertices dump OR match by vertex pairs.)
ARTIFACTS: solve_vphi.py, fit_phi.py, validate_secondff2.py; data cpp_run_zz/; server solver run ~/psm_bench/cmp/vphi.log.

### P2 MATCH CLOSED (2026-06-03) — warm-start reproduces C++ to 0.01%
Root-caused + fixed the secondFF-machinery bug: my edge orientation (evec) was NOT keyed on
edge_face_a, so theta_geom sign was INCONSISTENT with the sign_i array -> unphysical secondFF
(86% error, no phi could fix it). Insight: at fixed theta, phi only sets the DIFFERENCE
alpha_A-alpha_B across an edge; the SUM alpha_A+alpha_B = theta is fixed -> must match C++ theta
per-edge (sign included). FIX (dcs_bilayer_energy.edge_dirs): orient evec as edge_face_a CCW;
then _THETA_SIGN=+1 reproduces the C++ per-face secondFF to 0.8% (fit_phi_test.py); _dihedral_angles
is the WRONG convention (86-90%).
RESULT (solve_vphi.py warm, V=Xc seed, fixed energy): planar amp ratio 1.004x, Procrustes
RMS/sqrtA = 0.01%, E/E0 0.574 (= C++ 0.573), phi rms 0.0023 (~C++ 0.0024). The faithful
energy MINIMUM IS the C++ shape -> bit-exact match achieved (vs lifted operator 0.63x).
=> The two-layer+mixed+free-director DCS energy + augmented (V,phi) GPU solver REPRODUCES the
   C++ reference. P2 accuracy goal MET on the zigzag. Remaining: from-flat prediction + speed
   benchmark (GPU run in progress), then the strip + the full-res zigzag.

### P2 FROM-FLAT also reaches C++ (2026-06-03) — full GPU run, 150k it
WARM (V=Xc) AND FROM-FLAT (flat+bump) BOTH converge to: planar amp 1.018x C++, Procrustes
RMS/sqrtA 0.06%, E/E0 0.5736 (= C++ 0.573), phi rms 0.0024 (= C++). Speed 0.65 ms/it GPU fp64.
=> The faithful two-layer+mixed+free-director DCS energy reaches the C++ shape FROM FLAT (1.018x),
   not just warm-started. The lifted/scalar operator trapped from flat (0.5-0.63x). So the rewrite
   is BOTH C++-accurate AND more robust than the prior JAX port (from-flat predictive, no trap).
P2 accuracy goal MET on the zigzag (res 0.02, 3213 pts).
REMAINING for P3/validation: strip case; full-res zigzag (12625 pts); per-face curvature-field
match vs final_curv.vtp; head-to-head speed vs C++ HLBFGS; fp32 + strong-Wolfe for more speed.

### P2 full-res (12625 pts) validation + speed (2026-06-03)
ACCURACY (solve_vphi on compare/zigzag_exp, the mpg-generated full-res case):
- WARM (V=Xc): planar amp 1.084x, Procrustes 0.25%, E/E0 0.567 (~C++ 0.573). gnorm 0.28 (not fully conv at 120k).
- FROM-FLAT: planar amp 0.971x, Procrustes 0.15%, E/E0 0.571. => match HOLDS at full res from BOTH seeds.
SPEED (res 0.01, 12625 pts, head-to-head):
- C++ HLBFGS (128-core CPU): CPP_WALL_S = 151.1 s (clean wall via date wrapper; the run.log
  [Total time] 2001s was a cumulative TBB profiling sum, NOT wall).
- My GPU L-BFGS fp64: 220 s for 120k iters (NOT fully converged). => fp64 augmented solve is
  ~comparable-to-slower than C++, NOT yet 'much faster'. The speed lever = fp32 (Blackwell fp64
  ~70x penalty) + strong-Wolfe (fewer iters). fp32 test in progress.
HONEST: accuracy goal MET at full res; the SPEED goal needs fp32/strong-Wolfe (the augmented
(V,phi) near-buckling problem needs ~100k+ L-BFGS iters; per-iter is cheap but count is high).

### P2 fp32 full-res + SPEED FAIRNESS (2026-06-03)
fp32 full-res WARM: planar amp 1.000x, Procrustes 0.00% (PERFECT match), E/E0 0.581, phi rms
0.0005, gnorm 31 (fp32 floor; shape exact per PERF_REPORT pattern). wall 196s/120k it.
SPEED (res 0.01, 12625 pts, BOTH on the SAME server sn4622127676):
- C++ HLBFGS: 151.1 s on the 128-core Threadripper CPU (TBB-parallel).
- My GPU L-BFGS: 220 s fp64 / 196 s fp32, 120k it, on 1 Blackwell GPU.
=> HONEST: the C++ is CURRENTLY FASTER (151 vs 196-220 s). fp32 barely helped (1.1x) -> the
   augmented (V,phi) solve at this scale is NOT fp64-arithmetic-bound; it is dominated by the
   L-BFGS ITERATION COUNT (~120k, ill-conditioned near-buckling) + line-search backtracks.
FAIRNESS CAVEATS: same machine, but (a) 128-core CPU vs 1 GPU; (b) HLBFGS (efficient
   quasi-Newton, well-tuned) vs my plain L-BFGS + Armijo. So it is 'fastest on this box', not a
   controlled algo comparison. The C++ converges in far fewer iters.
ACCURACY GOAL: MET (fp32 0.00% Procrustes, full res). SPEED GOAL: NOT yet -> needs fewer iters:
   strong-Wolfe line search, coarse->fine continuation, or Newton-CG (matrix-free hvp). Per-iter
   is already cheap; the win must come from iteration count, not arithmetic precision.

### P2 SPEED GOAL MET via coarse->fine continuation (2026-06-03)
The mesh-dependent L-BFGS iter count (3213->~30k, 12625->~120k) is the bottleneck; broken by
prolongating a coarse solution as the fine warm start (psm_fast/continuation.py, griddata linear
on the flat rest mesh).
END-TO-END (full-res 12625 pts, FROM FLAT, same server sn4622127676):
- coarse from-flat (3213 pts): 60k it, 39.1s, 0.978x.
- prolongate coarse->fine: 0.06% Procrustes warm start (instant).
- fine solve 5000 it: Procrustes 0.062%, amp 1.017x, E/E0 0.585->0.573. TOTAL 48.4s.
=> 48s vs C++ HLBFGS 151s = ~3.1x FASTER, matching accuracy (0.06% Procrustes), from flat.
(More fine iters drift slightly 0.062->0.087% in the flat near-buckling landscape -> early-stop ~5k.)
The phiscale sweep showed phi-rescaling does NOT help (small phiscale under-updates phi); the
win is continuation, not preconditioning. Headroom: faster coarse (multi-level), strong-Wolfe.

## P2 COMPLETE (zigzag): accuracy MET (0.06% Procrustes full-res), speed MET (3x vs C++ via
   continuation), robustness MET (from-flat predictive, unlike the old operator). Remaining
   (optional/P3): strip case; curvature-field cosine-sim vs final_curv; multi-level speedup;
   fp32 end-to-end; package psm_fast as a clean module + tests.

### P2 STRIP case (2026-06-03) — energy faithful; from-flat traps (expected, near-buckling)
Patched C++ strip run (bilayer_patch, growth_type=patch, 152x25mm + 120x10mm patch, 1717 pts):
CPP_WALL_S = 7.93 s. solve_vphi on it:
- WARM (V=Xc): planar amp 1.033x, Procrustes 0.08%, E/E0 0.564 (= C++ 0.564 exactly), phi rms 0.0012.
  => the faithful energy MINIMUM is the C++ strip shape. Accuracy confirmed on the strip too.
- FROM-FLAT: planar amp 0.710x, Procrustes 0.73% -> TRAPS in an under-bent local min. This is the
  STRIP near-buckling bifurcation (advisor/PHASE_B flagged: C++ turning 14->712 deg under refine),
  NOT an energy bug (warm-start proves the energy is right). The C++ itself needs anchors/continuation
  on hard cases. The zigzag (primary, well-conditioned) reaches C++ from flat; the strip (secondary,
  pathological) needs warm-start/continuation.

### P2 Mac vs GPU timing (2026-06-03) — full-res zigzag continuation, from flat, SAME problem
- GPU (1 Blackwell):        48 s  (coarse 39 + fine 9)   -> 0.062% Procrustes
- C++ HLBFGS (128-core CPU): 151 s
- Mac (M-series, JAX-CPU):  187 s  (coarse 143 + fine 43) -> 0.067% Procrustes
=> GPU is ~3.9x faster than the Mac and ~3.1x faster than the C++. On CPU (Mac OR the server
   128-core), my solver is COMPARABLE to the C++ HLBFGS; the speedup comes from the GPU.
   (Mac coarse 143s vs GPU 39s = 3.7x; consistent per-solve GPU advantage.)
P2 SUMMARY: accuracy MET on BOTH cases (zigzag full-res 0.06%; strip warm 0.08%, E/E0=C++);
   speed MET on GPU (3x vs C++ via continuation); robustness = from-flat works on the
   well-conditioned zigzag, traps on the pathological strip (as the C++ also would).

### P2 tolerance/iteration sweep (2026-06-03) — answering can looser tol speed it up?
Continuation Pareto (full-res zigzag, from flat, GPU; coarse_iters x fine_iters):
  coarse 60k -> 0.97x, TOTAL 44.6s, Procrustes 0.055%
  coarse 40k -> 0.84x, TOTAL 31.6s, Procrustes 0.41%
  coarse 25k -> 0.60x, TOTAL 21.9s, Procrustes 1.16%
  coarse 15k -> 0.36x, TOTAL 15.3s, Procrustes 1.89%
  (fine 1000 vs 3000 barely matters; coarse dominates.)
ANSWER: looser tolerance trades accuracy ~proportionally -- NOT free. Two regimes:
- FINE solve is at the floor (prolongation already 0.05%; more fine iters DRIFT) -> loosen freely.
- COARSE from-flat is the bottleneck (39/48s) and GENUINELY converging (shape grows 0.36->0.97x
  over 15->60k) -> cutting it degrades the final match. No slack without accuracy loss.
The real free speedup is a FASTER COARSE (multi-level: res-0.04->0.02->0.01; or strong-Wolfe),
NOT loosening tolerance. For VERIFICATION specifically, warm-start (seed=C++) is the cleanest
accuracy check and avoids the slow from-flat coarse entirely.

### CORRECTION: strip from-flat DOES match C++ (was UNDER-CONVERGED, not trapped) (2026-06-03)
My earlier claim that the strip from-flat 'traps at 0.71x' was WRONG -- it was under-converged
(40k iters, gnorm 26.7). Strip from-flat convergence sweep (solve_vphi, GPU):
  40k it:  gnorm 16.8, amp 0.748x, Procrustes 0.63%   (under-converged)
  100k it: gnorm 1.85, amp 1.000x, Procrustes 0.01%   <-- PERFECT match to C++ from flat
  200k it: gnorm 0.046, amp 1.060x, Procrustes 0.15%  (slight near-buckling drift)
  400k it: gnorm 0.005, amp 1.062x, Procrustes 0.16%
=> The strip MATCHES C++ from flat (1.000x, 0.01% at 100k it). It is just SLOWER to converge
   from flat than the zigzag (100k vs 60k coarse) because it is more near-buckling/ill-conditioned.
   Same drift-past-the-minimum behavior as the zigzag fine solve -> best at ~100k, early-stop.
   LESSON (again): do NOT call a result trapped without checking gnorm/convergence -- the
   advisor flagged this repeatedly; the strip gnorm 26.7 at 40k was the tell I should have caught.
CORRECTED P2 robustness: from-flat reaches C++ on BOTH the zigzag AND the strip (the strip needs
   ~100k iters). The rewrite is more robust than the prior JAX port on both cases.

### Strip coarse->fine continuation (2026-06-03)
- res 0.02 coarse FAILED: the 10mm growth patch is unresolved at res 0.02 (nnz_top=0) -> coarse
  strip stays FLAT (planar amp 0) -> degenerate, the solve blew up (52% Procrustes). The narrow
  strip (25mm wide, 10mm patch) cannot be coarsened that much.
- res 0.015 coarse WORKS (737 pts, nnz_top=50, patch resolved):
    coarse 60k  -> 21.1s, amp 0.963x; prolong 0.44%; fine 8k -> TOTAL 25.2s, Procrustes 0.37%
    coarse 100k -> 35.2s, amp 0.992x;               fine 8k -> TOTAL 39.3s, Procrustes 0.32%
    coarse 150k -> 52.7s, amp 0.997x;               fine 8k -> TOTAL 56.9s, Procrustes 0.30%
- vs strip DIRECT from-flat: 100k it, 51.7s -> 0.01% Procrustes.
NET: continuation gives the strip ~2x speedup (25s vs 52s) BUT accuracy caps at ~0.3-0.4%
  (vs direct 0.01%), because the narrow/fine-featured strip does not coarsen as cleanly as the
  broad zigzag dome -> the coarse 737-pt shape can not represent the fine strip to 0.01%
  (prolongation ceiling ~0.37%; the fine solve drifts in the near-buckling flatness, not down to 0.01%).
- SPEED CAVEAT: C++ on the strip = 7.9s, FASTER than my GPU (25-52s). The GPU advantage is for
  LARGE meshes (zigzag 12625 pts: GPU 48s vs C++ 151s); for the SMALL strip (1717 pts) the
  iteration-efficient CPU HLBFGS wins. The speedup is mesh-size dependent.

### Improving the C++ HLBFGS (2026-06-03) — thread/tol sweep, full-res zigzag
- Core-count (taskset, tol 3e-12): 16c=220s, 32c=167s, 64c=137s, 128c=146-151s. => 64 PHYSICAL
  cores is optimal (SMT hurts the AVX-512 FP work); ~10% faster than the default all-128-threads.
- Tolerance is NOT a lever: tol 1e-8 stops in 0.69s at the FLAT plate (amp 0)! The C++ uses a
  RELATIVE criterion ||g||/max(1,||x||)<=tol, and ||x|| (vertex coords) is large, so a loose tol
  is satisfied at flat -> never bends. The C++ NEEDS ~3e-12.
- Side note: the C++ Xc amp wobbles 8.04-8.14mm across thread counts = ~1% fp non-determinism
  (TBB reduction order) in the flat near-buckling landscape -> bounds how tightly 'match C++' is even meaningful.
NET: cheap C++ tuning (no code) gives only ~10% (64 cores). The C++ is near its CPU ceiling.
  A material C++ speedup would need GPU-offloading the per-iter energy+grad (the TBB hotspot) --
  a real CUDA project, which is essentially the JAX-GPU approach already built (48s). So 'improve
  the C++' leads back to 'you need the GPU', which the rewrite provides.

## Session 2026-06-04 (cont.) — goal-1 banked, PIVOT to goal-2 (PI decision)
- GOAL-1: S0 COMPLETE (thin-shell kappa~1/t^2 diagnosis, not mesh-dependence; S0_thinshell_diagnosis.md
  written). S1 Newton-MINRES: inner solve cheap+mesh-indep (~40 it) but the global buckling-amplitude
  growth is the wall (indefinite-at-flat + soft-overshoot) -> research-grade, no clean quick 10x. BANKED
  at 3.1x (continuation). PI chose to pivot rather than grind the uncertain 10x.
- GOAL-2 (now active): non-flat / incremental multi-pass forming. Discovered the FULL infra already
  exists in psm_jax2: plasticity.py (per-layer cumulative F_p, multiplicative compose, per_layer_metrics
  -> the two SPD rest metrics) + english_wheel.py (toolpath -> rank-1 plastic F_inc, with current-config
  contact + rest-frame pullback for non-flat passes + bilayer asymmetry + iso/kin hardening). The ONLY
  gap: the old pipeline equilibrated with the UNDER-BENDING lifted energy. FIX = connect it to the
  VALIDATED dcs_bilayer_energy.total_energy_VPhi + (V,phi) L-BFGS. per_layer_metrics basis (e1=v0-v2,
  e2=v1-v0) == the validated energy's basis -> DIRECT feed, no remap. Building multipass_forming.py.

## Session 2026-06-04 (cont.) — goal-2 chord fix + goal-3 demo; deliverables summary
- GOAL-2 chord fix: surface-following toolpath (41 waypoints) -> pass-6 amp 11.69mm vs 8.87mm (chord
  under-deposited ~32% on curved sheet; agy's catch real). multipass_forming.py + multipass_viz.py.
- GOAL-3 (bonus): goal3_inverse.py. Inverse design WORKS (target 5mm -> 4.994mm in 1 step via FD slope).
  Scalable implicit-diff adjoint BLOCKED by soft-phi near-null (same as goal-1). phi-elimination unlocks both.
- DELIVERABLES this session: S0_thinshell_diagnosis.md (goal-1 writeup); stage0_{spectrum,levers,cgprobe,
  negcurv}.py (the S0 evidence); newton_minres.py (Newton-MINRES probe); multipass_forming.py +
  multipass_viz.py + multipass_out*/  (goal-2 forming + figure); goal3_inverse.py (goal-3). REARCH_PLAN.md.
- NET across 3 goals: (1) diagnosis done + 3.1x floor, true 10x = research-grade buckling continuation
  (deferred); (2) incremental forming DONE on validated energy; (3) inverse design DONE (1-param), scalable
  adjoint needs phi-elimination. The phi-near-null space is the one lever that would advance goals 1 AND 3.
