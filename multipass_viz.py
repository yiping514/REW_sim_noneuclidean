"""Visualize the multi-pass forming run: progressive 3D shapes + amplitude/curvature growth."""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "multipass_out"))
    ap.add_argument("--png", default="multipass_forming.png")
    a = ap.parse_args()
    F = np.load(os.path.join(a.dir, "faces.npy"))
    shapes = sorted(glob.glob(os.path.join(a.dir, "shape_pass*.npy")),
                    key=lambda s: int(s.split("pass")[-1].split(".")[0]))
    rows = json.load(open(os.path.join(a.dir, "summary.json")))
    npass = len(shapes)
    picks = sorted(set([0, npass // 2, npass - 1]))                # pass 1, mid, last
    fig = plt.figure(figsize=(5 * len(picks), 8.5))
    zmax = max(np.load(s)[:, 2].max() for s in shapes)
    zmin = min(np.load(s)[:, 2].min() for s in shapes)
    for j, pi in enumerate(picks):
        V = np.load(shapes[pi]) * 1e3                              # m -> mm
        ax = fig.add_subplot(2, len(picks), j + 1, projection="3d")
        ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, cmap="viridis",
                        edgecolor="none", linewidth=0, antialiased=True,
                        vmin=zmin * 1e3, vmax=zmax * 1e3)
        ax.set_title(f"after pass {pi+1}  (amp {rows[pi]['amp_mm']:.2f} mm)")
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
        ax.set_zlim(zmin * 1e3, zmax * 1e3)
        try: ax.set_box_aspect((1, 1, 0.6))
        except Exception: pass
    p = [r["pass_"] for r in rows]
    ax1 = fig.add_subplot(2, 2, 3)
    ax1.plot(p, [r["amp_mm"] for r in rows], "o-", label="planar amplitude")
    ax1.plot(p, [r["zspan_mm"] for r in rows], "s--", label="z-span")
    ax1.set_xlabel("pass #"); ax1.set_ylabel("[mm]"); ax1.grid(alpha=0.3); ax1.legend()
    ax1.set_title("progressive forming (amplitude grows per pass)")
    ax2 = fig.add_subplot(2, 2, 4)
    ax2.plot(p, [r["kappa_h"] for r in rows], "^-", color="C3", label="max |kappa|*h (bound 1.5)")
    ax2.plot(p, [r["eps_max"] for r in rows], "v-", color="C2", label="max accumulated eps_p")
    ax2.axhline(1.5, color="r", ls=":", alpha=0.5)
    ax2.set_xlabel("pass #"); ax2.set_ylabel("dimensionless"); ax2.grid(alpha=0.3); ax2.legend()
    ax2.set_title("rest curvature & plastic strain accumulation")
    fig.suptitle(f"Incremental multi-pass English-wheel forming ({npass} passes, validated DCS energy)",
                 fontsize=13)
    fig.tight_layout()
    out = os.path.join(a.dir, a.png); fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
