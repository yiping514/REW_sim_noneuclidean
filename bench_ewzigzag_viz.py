"""Figure for the EW zigzag-bilayer speed benchmark (measured 2026-06-06 on psm-cluster).
psm_fast (JAX continuation, Blackwell GPU) vs C++ HLBFGS (the dataset's zigzag PSM build, 128-core Threadripper),
SAME case, swept mesh size; both converged; psm_fast Procrustes vs the C++ shape reported."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

nV   = np.array([3213, 12625, 25311])
cpp  = np.array([24.4, 140.3, 368.1])      # C++ HLBFGS wall s (all HLBFGS return=2, converged)
fast = np.array([26.1, 31.7, 36.3])        # psm_fast continuation total wall s
proc = [None, 0.47, 0.25]                  # Procrustes % vs C++ Xc (rewrite fidelity)
gain = cpp / fast

fig = plt.figure(figsize=(13, 5.2))

axA = fig.add_subplot(1, 2, 1)
axA.loglog(nV, cpp, "o-", color="#C44E52", lw=2, ms=8, label="C++ HLBFGS — 128-core Threadripper")
axA.loglog(nV, fast, "s-", color="#4C72B0", lw=2, ms=8, label="psm_fast continuation — Blackwell GPU")
for x, c, f in zip(nV, cpp, fast):
    axA.annotate(f"{c:.0f}s", (x, c), textcoords="offset points", xytext=(4, 6), fontsize=8, color="#C44E52")
    axA.annotate(f"{f:.0f}s", (x, f), textcoords="offset points", xytext=(4, -12), fontsize=8, color="#4C72B0")
axA.set_xlabel("mesh size (vertices)"); axA.set_ylabel("wall-clock to converged solution [s]")
axA.set_title("Same zigzag-bilayer forming, both converged to the same shape", fontsize=10)
axA.grid(alpha=0.3, which="both"); axA.legend(fontsize=8.5, loc="upper left")

axB = fig.add_subplot(1, 2, 2)
axB.semilogx(nV, gain, "^-", color="#55A868", lw=2, ms=9)
axB.axhline(1.0, color="k", ls=":", alpha=0.6)
for x, g, p in zip(nV, gain, proc):
    lab = f"{g:.1f}×" + (f"\n({p:.2f}% Proc.)" if p else "")
    axB.annotate(lab, (x, g), textcoords="offset points", xytext=(6, 6), fontsize=9, color="#2f6b43")
axB.set_xlabel("mesh size (vertices)"); axB.set_ylabel("speed gain  (C++ wall / psm_fast wall)")
axB.set_title("Gain widens with scale: ~1× small → 10× at dataset scale", fontsize=10)
axB.grid(alpha=0.3, which="both"); axB.set_ylim(0, 11.5)

fig.suptitle("psm_fast vs C++ HLBFGS on the English-wheel zigzag-bilayer forming (the dataset's solver lineage)",
             fontsize=12, y=0.99)
note = ("C++ = ~/psm_mpg/PSM2025 zigzag bilayer_growth build (generated the dataset); all runs HLBFGS return=2 "
        "(genuine min, tol 3e-12).  psm_fast = coarse→fine continuation; Procrustes 0.25–0.47% vs the C++ "
        "shape (rewrite fidelity).\nWhy it scales: C++ HLBFGS iteration count grows with mesh (24→140→368s); "
        "continuation keeps psm_fast ~flat (26→32→36s).  Honest: at 3k verts psm_fast ties C++ "
        "(a ~26s from-flat coarse-solve floor) — the win is at scale. Dataset solver: 2–30 min/record.")
fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=8.0, family="monospace", wrap=True)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_out", "speed_benchmark_ewzigzag.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=130, bbox_inches="tight")
print("saved", out)
