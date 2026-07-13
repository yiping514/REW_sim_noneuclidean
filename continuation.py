"""Coarse->fine continuation: the mesh-dependent L-BFGS iteration count (3213->~30k,
12625->~120k) is broken by prolongating a coarse solution as the fine warm start. Here we
prolongate the COARSE C++ shape (interpolated onto the fine rest mesh) and time how fast the
fine solve converges from it vs the ~120k from-scratch. (The full pipeline adds a ~20s coarse
solve, which itself reaches C++ from flat.)"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
from ondevice_lbfgs import build_lbfgs
import dcs_bilayer_energy as dbe
from scipy.interpolate import griddata

M = np.array([[0., -1.], [1., -1.]]); to = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)


def load(data, tag="bilayer_zigzag"):
    p = lambda s: os.path.join(data, f"{tag}_{s}.dat")
    V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
    a_bot = jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot"))))
    a_top = jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))))
    bform = jnp.asarray(to(io.read_perface_2x2(p("init_bform"))))
    Xc = io.read_vertices(p("final_Xc"))
    cpp = {q.split()[0]: float(q.split()[-1]) for q in open(p("energies")) if len(q.split()) >= 2}
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    Eref = abs(cpp["bottomstretching_aa"] + cpp["topstretching_aa"])
    return dict(V=V, F=F, Fj=Fj, a_bot=a_bot, a_top=a_top, bform=bform, Xc=Xc, edges=edges,
                fe=fe, signs=signs, va=va, vb=vb, Eref=Eref, nV=V.shape[0],
                nE=int(np.asarray(edges.edge_v0).shape[0]))


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]; return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


def procrustes(A, B):
    Ac, Bc = A - A.mean(0), B - B.mean(0); U, S, Vt = np.linalg.svd(Ac.T @ Bc); best = None
    for dd in ([1, 1, 1.], [1, 1, -1.]):
        R = Vt.T @ np.diag(dd) @ U.T; r = np.sqrt(((Ac @ R.T + B.mean(0) - B) ** 2).sum(1).mean())
        best = r if best is None or r < best else best
    return best


def make_min(d):
    nV = d["nV"]
    def unflat(x): return x[:3 * nV].reshape(nV, 3), x[3 * nV:]
    def E(x):
        V, ph = unflat(x)
        return dbe.total_energy_VPhi(V, ph, d["Fj"], d["edges"], d["fe"], d["signs"], d["va"], d["vb"],
                                     d["a_bot"], d["a_top"], d["bform"], 1.0, 0.33, 5e-4) / d["Eref"]
    return build_lbfgs(E, jax.value_and_grad(E), 10), unflat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", default=os.path.expanduser("~/psm_mpg/run_zz"))
    ap.add_argument("--fine", default=os.path.expanduser("~/psm_mpg/run_zz_full"))
    ap.add_argument("--coarse_iters", type=int, default=40000)
    ap.add_argument("--fine_iters", type=int, default=3000)
    ap.add_argument("--tag", default="bilayer_zigzag")
    a = ap.parse_args()
    cz = load(a.coarse, a.tag); fz = load(a.fine, a.tag)
    sqrtA = np.sqrt(0.5 * np.linalg.norm(np.cross(fz["V"][fz["F"][:, 1]] - fz["V"][fz["F"][:, 0]],
                                                  fz["V"][fz["F"][:, 2]] - fz["V"][fz["F"][:, 0]]), axis=1).sum())
    print(f"coarse nV={cz['nV']}  fine nV={fz['nV']}  fine C++ amp={planar_amp(fz['Xc']):.3f}mm")

    # 1) solve the COARSE problem FROM FLAT (the realistic scenario), timed
    minc, unflatc = make_min(cz)
    rng = np.random.default_rng(0); seedc = cz["V"].copy(); seedc[:, 2] += 5e-4 * rng.standard_normal(cz["nV"])
    xc0 = jnp.asarray(np.concatenate([seedc.reshape(-1), np.zeros(cz["nE"])]))
    minc(xc0, 5, jnp.asarray(0.0))                        # compile
    tc = time.time(); xc, _, _, nitc = minc(xc0, a.coarse_iters, jnp.asarray(1e-11)); jax.block_until_ready(xc)
    w_coarse = time.time() - tc; Vc_sol = np.asarray(unflatc(xc)[0])
    print(f"coarse from-flat: {int(nitc)} it, {w_coarse:.1f}s, amp ratio {planar_amp(Vc_sol)/planar_amp(cz['Xc']):.3f}")
    # 2) prolongate the SOLVED coarse onto the fine rest mesh (linear in flat (x,y); nearest fill)
    src = cz["V"][:, :2]; dst = fz["V"][:, :2]
    Vf0 = np.stack([griddata(src, Vc_sol[:, k], dst, method="linear") for k in range(3)], 1)
    nanm = np.isnan(Vf0).any(1)
    if nanm.any():
        Vfn = np.stack([griddata(src, cz["Xc"][:, k], dst, method="nearest") for k in range(3)], 1)
        Vf0[nanm] = Vfn[nanm]
    print(f"prolongated coarse->fine: amp={planar_amp(Vf0):.3f}mm  Procrustes vs fine C++ = "
          f"{procrustes(Vf0, fz['Xc'])/sqrtA*100:.2f}%  (warm-start quality)")

    minimize, unflat = make_min(fz)
    x = jnp.asarray(np.concatenate([Vf0.reshape(-1), np.zeros(fz["nE"])]))
    minimize(x, 5, jnp.asarray(0.0))                      # compile
    t0 = time.time()
    xf, ff, gf, nit = minimize(x, a.fine_iters, jnp.asarray(1e-12)); jax.block_until_ready(xf)
    w_fine = time.time() - t0
    Vf = np.asarray(unflat(xf)[0]); pr = procrustes(Vf, fz["Xc"]) / sqrtA * 100
    tot = w_coarse + w_fine
    print(f"  [fine {int(nit)} it] amp ratio {planar_amp(Vf)/planar_amp(fz['Xc']):.3f}  Procrustes {pr:.3f}%  "
          f"E/E0={float(ff):.4f}")
    print(f"=> coarse_iters={a.coarse_iters} fine_iters={a.fine_iters}: TOTAL {tot:.1f}s "
          f"(coarse {w_coarse:.1f}+fine {w_fine:.1f}) | Procrustes {pr:.3f}% vs C++ HLBFGS 151s")


if __name__ == "__main__":
    main()
