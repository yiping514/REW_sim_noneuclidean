"""Run several dataset records at a FIXED swell gtop (the one calibrated on shape2/zigzag_000001) and report
per-record z-span + z-field correlation vs the dataset STL. Tests whether ONE swell value reproduces the set
(predictive) or each record needs its own (a fit). Each record: its own panel + native zigzag params + solve."""
import argparse, csv, os, struct, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from psm_jax2.operators import build_edge_topology
from psm_jax2.geometry import procedural_rectangle
from ondevice_lbfgs import build_lbfgs_param
import dcs_bilayer_energy as dbe
from zigzag_growth import zigzag_aforms


def stl_xyz(path):
    n = struct.unpack("<I", open(path, "rb").read(84)[80:84])[0]
    if 84 + 50 * n == os.path.getsize(path):
        d = open(path, "rb").read()[84:84 + n * 50]
        r = np.frombuffer(d, np.uint8).reshape(n, 50)[:, :48].copy().view(np.float32).reshape(n, 12)
        return np.unique(np.concatenate([r[:, 3:6], r[:, 6:9], r[:, 9:12]]).astype(float), axis=0)
    xs = [[float(t) for t in l.split()[1:]] for l in open(path) if l.split()[:1] == ["vertex"]]
    return np.unique(np.array(xs), axis=0)


def raster(V, r, n=200):
    xy = V[:, :2] - V[:, :2].mean(0); z = V[:, 2] - V[:, 2].mean()
    g = np.linspace(-r, r, n); X, Y = np.meshgrid(g, g)
    return griddata(xy, z, (X, Y), method="linear")


def solve_record(rec, gtop, maxiter):
    L_x = float(rec["panel_x_cm"]) * 1e-2; L_y = float(rec["panel_y_cm"]) * 1e-2
    w = float(rec["w_mm"]); edge_mm = float(np.clip(w / 2.5, 2.5, 4.5))
    nx = max(24, round(L_x * 1e3 / edge_mm)); ny = max(24, round(L_y * 1e3 / edge_mm))
    V0, F0 = procedural_rectangle(L_x, L_y, nx, ny, center=True)
    V = np.asarray(V0); F = np.asarray(F0); nV = V.shape[0]; Fj = jnp.asarray(F)
    edges = build_edge_topology(jnp.asarray(V), Fj); nE = int(np.asarray(edges.edge_v0).shape[0])
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    bform = jnp.zeros((F.shape[0], 2, 2))

    def E(x, p):
        ab, at = p; Vv = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(Vv, ph, Fj, edges, fe, signs, va, vb, ab, at, bform, 1.0, 0.33, 5e-4)
    minimize = build_lbfgs_param(lambda x, p: E(x, p), jax.value_and_grad(lambda x, p: E(x, p)), 10)
    ab, at = zigzag_aforms(V, F, N=int(rec["N"]), lv_mm=float(rec["lv_mm"]), alpha_deg=float(rec["alpha_deg"]),
                           w_mm=w, gtop=gtop, gbot=0.0, ortho=0.0, rotation_deg=float(rec["rotation_deg"]),
                           profile_mode="uniform", psm_basis=True)
    band = int((np.abs(at - ab).reshape(len(F), -1).max(1) > 1e-12).sum())
    ab, at = jnp.asarray(ab), jnp.asarray(at)
    rng = np.random.default_rng(0); seed = V.copy(); seed[:, 2] += 5e-4 * rng.standard_normal(nV)
    x0 = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(nE)]))
    minimize(x0, (ab, at), 5, jnp.asarray(0.0))
    g0 = float(jnp.linalg.norm(jax.grad(lambda x: E(x, (ab, at)))(x0)))
    x, f, gn, nit = minimize(x0, (ab, at), maxiter, jnp.asarray(1e-9 * g0)); jax.block_until_ready(x)
    Vf = np.asarray(x)[:3 * nV].reshape(nV, 3)
    return Vf, float((Vf[:, 2].max() - Vf[:, 2].min()) * 1000), nV, band, int(nit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--stl_dir", required=True)
    ap.add_argument("--records", required=True, help="comma list of shape/file_id")
    ap.add_argument("--gtop", type=float, default=0.0024); ap.add_argument("--maxiter", type=int, default=50000)
    ap.add_argument("--out", default=os.path.join(HERE, "validate_out", "dataset_records.png"))
    a = ap.parse_args()
    rows = {(r["shape_id"], r["file_id"]): r for r in csv.DictReader(open(a.csv))}
    recs = [tuple(s.split("/")) for s in a.records.split(",")]
    print(f"jax {jax.devices()[0]}  FIXED gtop={a.gtop}\n"
          f"{'record':24} {'lv':>4} {'w':>3} {'rot':>4} {'panel':>9} {'nV':>6} {'band%':>6} {'ds_z':>6} {'mine_z':>6} {'ratio':>5} {'|corr|':>6}")
    out = []
    for shp, fid in recs:
        rec = rows[(shp, fid)]
        ds = stl_xyz(os.path.join(a.stl_dir, f"{shp}_{fid}.stl")); ds = ds.copy(); ds[:, :3] *= 0.01
        dz = (ds[:, 2].max() - ds[:, 2].min()) * 1000
        rr = 0.5 * (ds[:, :2].max(0) - ds[:, :2].min(0)).max()
        Zd = raster(ds, rr); nd = (Zd - np.nanmean(Zd)); nd /= (np.nanstd(nd) + 1e-30)
        Vf, mz, nV, band, nit = solve_record(rec, a.gtop, a.maxiter)
        Zm = raster(Vf, rr); m = np.isfinite(Zm) & np.isfinite(nd)
        nm = (Zm - np.nanmean(Zm)); nm /= (np.nanstd(nm) + 1e-30)
        corr = abs(float(np.corrcoef(nm[m], nd[m])[0, 1]))
        out.append((shp, fid, rec, dz, mz, corr, Zm, Zd))
        print(f"{shp+'/'+fid:24} {rec['lv_mm']:>4} {rec['w_mm']:>3} {rec['rotation_deg']:>4} "
              f"{rec['panel_x_cm']+'x'+rec['panel_y_cm']:>9} {nV:>6} {100*band/ (2*nV):>5.1f} "
              f"{dz:>6.2f} {mz:>6.2f} {mz/dz:>5.2f} {corr:>6.3f}")
    corrs = np.array([o[5] for o in out]); ratios = np.array([o[4] / o[3] for o in out])
    print(f"\n=> {len(out)} records at fixed gtop={a.gtop}: |corr| mean {corrs.mean():.3f} (min {corrs.min():.3f}), "
          f"z-span ratio mean {ratios.mean():.2f} (range {ratios.min():.2f}-{ratios.max():.2f})")
    ncol = len(out)
    fig, ax = plt.subplots(2, ncol, figsize=(3 * ncol, 6))
    for j, (shp, fid, rec, dz, mz, corr, Zm, Zd) in enumerate(out):
        for row, Z, tag, z in [(0, Zm, "psm_fast", mz), (1, Zd, "dataset", dz)]:
            v = np.nanmax(np.abs(Z)); ax[row, j].imshow(Z, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower"); ax[row, j].axis("off")
        ax[0, j].set_title(f"{shp}/{fid}\nlv{rec['lv_mm']} w{rec['w_mm']} rot{rec['rotation_deg']}\n"
                           f"psm {mz:.1f}mm corr{corr:.2f}", fontsize=7.5)
        ax[1, j].set_title(f"dataset {dz:.1f}mm", fontsize=7.5)
    fig.suptitle(f"6 dataset records at FIXED gtop={a.gtop} — top: psm_fast native zigzag, bottom: dataset", fontsize=11)
    fig.tight_layout(); fig.savefig(a.out, dpi=120, bbox_inches="tight"); print("saved", a.out)


if __name__ == "__main__":
    main()
