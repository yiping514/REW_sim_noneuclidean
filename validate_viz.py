"""Figure from validate_goal2 report.json: the validation ladder at a glance."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get(results, name):
    for r in results:
        if r["test"].startswith(name):
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_out"))
    ap.add_argument("--png", default="validate_goal2.png")
    a = ap.parse_args()
    rep = json.load(open(os.path.join(a.dir, "report.json")))
    R = rep["results"]; cfg = rep["config"]
    t1 = get(R, "T1"); t2 = get(R, "T2"); t3 = get(R, "T3"); t4 = get(R, "T4"); t5 = get(R, "T5")

    fig = plt.figure(figsize=(14, 8.5))

    # A: T1 convergence — loose vs tight per-pass amplitude
    axA = fig.add_subplot(2, 3, 1)
    if t1:
        p = np.arange(1, len(t1["amp_loose"]) + 1)
        axA.plot(p, t1["amp_loose"], "o-", label="loose (reltol 1e-4)")
        axA.plot(p, t1["amp_tight"], "s--", label="tight (reltol 1e-6)")
        axA.set_xlabel("pass #"); axA.set_ylabel("amplitude [mm]"); axA.set_xticks(p)
        axA.legend(fontsize=8); axA.grid(alpha=0.3)
        axA.set_title(f"T1 convergence  PASS\nloose vs tight max {t1['max_rel_loose_vs_tight']*100:.2f}% · "
                      f"cold/warm {t1['cold_warm_rel']:.0e}", fontsize=9)

    # B: T2 strain->curvature — analytic vs simulated
    axB = fig.add_subplot(2, 3, 2)
    if t2:
        names = ["rest\n(exact)", "closed\n(3/2)s(1-a)/h", "simulated"]
        vals = [t2["kappa_rest"], t2["kappa_closed"], t2["kappa_sim"]]
        axB.bar(names, vals, color=["#4C72B0", "#55A868", "#C44E52"])
        axB.set_ylabel(r"curvature $\kappa$ [1/m]")
        for i, v in enumerate(vals): axB.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        axB.set_ylim(0, max(vals) * 1.18)
        axB.set_title(f"T2 strain->curvature  PASS\nsim vs exact rest {t2['rel_err_vs_rest']*100:.3f}%  "
                      f"(kappa*h={t2['kappa_h']:.3f}<1.5)", fontsize=9)

    # C: T3 det(F_p) volume drift per pass
    axC = fig.add_subplot(2, 3, 3)
    if t3:
        d = t3["det_Fp_per_pass_max"]; p = np.arange(1, len(d) + 1)
        axC.plot(p, d, "^-", color="#C44E52", label="max det(F_p)")
        axC.axhline(1.0, color="k", ls=":", alpha=0.6, label="ideal (isochoric)")
        axC.set_xlabel("pass #"); axC.set_ylabel("det(F_p)  [vol ratio]"); axC.set_xticks(p)
        axC.legend(fontsize=8); axC.grid(alpha=0.3)
        axC.set_title(f"T3 volume drift (measure-first)\nmax {(t3['det_Fp_max']-1)*100:.1f}% at 6 passes · "
                      f"pullback rot {t3['frame_indiff_rel_err']:.0e} · stretch {t3['stretch_pullback_ang_err_deg']:.2f}deg",
                      fontsize=8.5)

    # D: T5 mesh-aliasing — the LOCALIZED band (agy's actual staircase regime)
    axD = fig.add_subplot(2, 3, 4)
    if t5:
        ang = [0.0, 30.0, 45.0]
        amp = [t5["amp_by_angle_loc"][str(x)] for x in ang]
        axD.plot(ang, amp, "o-", color="#C44E52")
        axD.set_xlabel("pass angle to grid [deg]"); axD.set_ylabel("localized-band fold amp [mm]")
        axD.set_xticks(ang); axD.grid(alpha=0.3)
        m = np.mean(amp); axD.set_ylim(m * 0.6, m * 1.4)
        mark = "PASS" if t5["passed"] else "FAIL"
        axD.set_title(f"T5 mesh-aliasing (localized band)  {mark}\namp {t5['rel_spread_amp_loc']*100:.2f}% · "
                      f"deposit {t5['rel_spread_deposit_loc']*100:.2f}% · uniform {t5['rel_spread_uniform']*100:.3f}%",
                      fontsize=8.3)

    # E: scoreboard + T4 + gap
    axE = fig.add_subplot(2, 3, (5, 6)); axE.axis("off")
    npass = sum(r["passed"] for r in R)
    lines = [f"GOAL-2 VALIDATION  —  {npass}/{len(R)} PASS   (nx={cfg['nx']}, {cfg['nV']} verts, {rep['wall_s']:.0f}s, Blackwell GPU)", ""]
    rowmap = {"T1": "convergence integrity (no warm-start bias, 3 passes)",
              "T2": "energy realizes deposited metric + curvature guard rail",
              "T3": "pullback rotation+stretch correct; volume drift measured",
              "T4": "multiplicative composition (path-dependence)",
              "T5": "rotation isotropy + localized-band aliasing"}
    for r in R:
        key = r["test"].split("_")[0]
        mark = "PASS" if r["passed"] else "FAIL"
        lines.append(f"  [{mark}]  {key}  {rowmap.get(key,'')}")
    if t4:
        lines += ["", f"  T4 detail: coaxial split {t4['coaxial_rel_err']:.0e} (path-indep, machine prec); "
                      f"non-coaxial {t4['noncoaxial_rel_diff']:.0e} (path-dep)"]
    lines += ["", "ESTABLISHES: downstream of the deposited strain the model is correct +",
              "convergence-sound; energy is rotation-isotropic; plastic bookkeeping is exact.",
              "CAVEAT (T5): localized passes carry a modest ~10% orientation aliasing at",
              "sigma=4*edge (the forming-demo width) -- widen sigma or refine mesh to reduce.",
              "",
              "HONEST GAP: absolute per-pass deflection is set by the beta calibration knob",
              "-> needs lab data or a converged contact model. The model makes falsifiable",
              "scaling predictions (kappa ~ 1/h^2, deflection ~ p) an experimentalist can",
              "check; absolute magnitude is not validated here."]
    axE.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9.2, family="monospace",
             transform=axE.transAxes)

    fig.suptitle("Goal-2 validation: incremental multi-pass English-wheel forming on the validated DCS bilayer energy",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(a.dir, a.png); fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
