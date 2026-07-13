"""Reproduce a dataset record with native zigzag growth: build the panel, deposit the record's zigzag
(zigzag_growth, no C++), sweep the one unknown swell gtop to match the record's z-span, and compare the
formed z-field to the dataset STL. The geometry is native (validated to C++ at 5e-16); gtop is the single
calibration the dataset manifest doesn't give."""
import argparse, os, struct, sys, time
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
    size = os.path.getsize(path)
    if 84 + 50 * n == size:
        d = open(path, "rb").read()[84:84 + n * 50]
        r = np.frombuffer(d, np.uint8).reshape(n, 50)[:, :48].copy().view(np.float32).reshape(n, 12)
        return np.unique(np.concatenate([r[:, 3:6], r[:, 6:9], r[:, 9:12]]).astype(float), axis=0)
    xs = [[float(t) for t in l.split()[1:]] for l in open(path) if l.split()[:1] == ["vertex"]]
    return np.unique(np.array(xs), axis=0)


def raster(V, r, n=200):
    xy = V[:, :2] - V[:, :2].mean(0); z = V[:, 2] - V[:, 2].mean()
    g = np.linspace(-r, r, n); X, Y = np.meshgrid(g, g)
    return griddata(xy, z, (X, Y), method="linear")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl", required=True); ap.add_argument("--panel_cm", type=float, default=40.0)
    ap.add_argument("--nx", type=int, default=110)
    ap.add_argument("--N", type=int, default=6); ap.add_argument("--lv_mm", type=float, default=100.0)
    ap.add_argument("--alpha_deg", type=float, default=5.0); ap.add_argument("--w_mm", type=float, default=10.0)
    ap.add_argument("--profile_mode", default="uniform")
    ap.add_argument("--gtops", default="0.004,0.008,0.015,0.025,0.04")
    ap.add_argument("--t", type=float, default=5e-4); ap.add_argument("--maxiter", type=int, default=60000)
    ap.add_argument("--out", default=os.path.join(HERE, "validate_out", "dataset_match.png"))
    a = ap.parse_args()

    ds = stl_xyz(a.stl); ds = ds.copy(); ds[:, :3] *= 0.01            # cm -> m
    dz = (ds[:, 2].max() - ds[:, 2].min()) * 1000
    L = a.panel_cm * 1e-2
    V0, F0 = procedural_rectangle(L, L, a.nx, a.nx, center=True)
    V = np.asarray(V0); F = np.asarray(F0); nV = V.shape[0]; Fj = jnp.asarray(F)
    edges = build_edge_topology(jnp.asarray(V), Fj); nE = int(np.asarray(edges.edge_v0).shape[0])
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    bform = jnp.zeros((F.shape[0], 2, 2)); Y, nu, t = 1.0, 0.33, a.t
    me = float(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1).mean())
    print(f"jax {jax.devices()[0]}  panel {a.panel_cm}cm nx={a.nx} nV={nV} edge={me*1e3:.2f}mm "
          f"(w={a.w_mm}mm -> {a.w_mm/(me*1e3):.1f} edges)  dataset z-span={dz:.3f}mm")

    def E(x, params):
        ab, at = params; Vv = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(Vv, ph, Fj, edges, fe, signs, va, vb, ab, at, bform, Y, nu, t)
    minimize = build_lbfgs_param(lambda x, p: E(x, p), jax.value_and_grad(lambda x, p: E(x, p)), 10)
    rng = np.random.default_rng(0); seed = V.copy(); seed[:, 2] += 5e-4 * rng.standard_normal(nV)
    x_seed = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(nE)]))

    def solve(gtop):
        ab, at = zigzag_aforms(V, F, N=a.N, lv_mm=a.lv_mm, alpha_deg=a.alpha_deg, w_mm=a.w_mm,
                               gtop=gtop, gbot=0.0, ortho=0.0, profile_mode=a.profile_mode, psm_basis=True)
        ab, at = jnp.asarray(ab), jnp.asarray(at)
        g0 = float(jnp.linalg.norm(jax.grad(lambda x: E(x, (ab, at)))(x_seed)))
        minimize(x_seed, (ab, at), 5, jnp.asarray(0.0))
        x, f, gn, nit = minimize(x_seed, (ab, at), a.maxiter, jnp.asarray(1e-9 * g0)); jax.block_until_ready(x)
        Vf = np.asarray(x)[:3 * nV].reshape(nV, 3)
        return Vf, float((Vf[:, 2].max() - Vf[:, 2].min()) * 1000), int(nit)

    rr = 0.5 * (ds[:, :2].max(0) - ds[:, :2].min(0)).max()
    Zd = raster(ds, rr); nd = (Zd - np.nanmean(Zd)); nd /= (np.nanstd(nd) + 1e-30)
    rows = []
    for gtop in [float(g) for g in a.gtops.split(",")]:
        t0 = time.time(); Vf, zspan, nit = solve(gtop); wall = time.time() - t0
        Zm = raster(Vf, rr); m = np.isfinite(Zm) & np.isfinite(nd)
        nm = (Zm - np.nanmean(Zm)); nm /= (np.nanstd(nm) + 1e-30)
        corr = float(np.corrcoef(nm[m], nd[m])[0, 1]); corr = abs(corr)   # sign set by imperfection
        rows.append((gtop, zspan, corr, nit, wall, Vf))
        print(f"  gtop={gtop:.4f}: z-span={zspan:.3f}mm (target {dz:.3f})  |corr|={corr:.3f}  {nit}it {wall:.0f}s")

    best = min(rows, key=lambda r: abs(r[1] - dz))                        # closest z-span
    gtop, zspan, corr, nit, wall, Vf = best
    print(f"=> best match gtop={gtop:.4f}: z-span {zspan:.3f}mm vs {dz:.3f}mm, |corr|={corr:.3f}")

    Zm = raster(Vf, rr)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for axi, Z, ttl in [(ax[0], Zm, f"psm_fast native zigzag\ngtop={gtop:.3f}, z-span {zspan:.2f}mm"),
                        (ax[1], Zd, f"dataset record (C++)\nz-span {dz:.2f}mm")]:
        v = np.nanmax(np.abs(Z)); axi.imshow(Z, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
        axi.set_title(ttl, fontsize=10); axi.axis("off")
    fig.suptitle(f"Dataset record shape2/zigzag_000001 — native zigzag vs dataset  |  |corr| {corr:.2f}", fontsize=11)
    fig.tight_layout(); fig.savefig(a.out, dpi=120, bbox_inches="tight"); print("saved", a.out)


if __name__ == "__main__":
    main()
