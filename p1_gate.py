"""P1 diagnostic — Gate 1 (energy-component match at the C++ shape) + Gate 2 (theta_c vs
the geometric dihedral). Decides cheap (conforming) vs expensive (free-director).

Method (server-free): evaluate the faithful two-layer energy at the C++ deformed shape Xc.
All 6 components scale linearly with Young's E, so the ratio cpp_i / mine_i is CONSTANT
across all 6 iff the port is faithful AND the directors theta are right. Stretching (aa) is
theta-independent (tests port/basis/nu/Xc alone); bending (bb) + mixed (ab) test theta too.
  - conforming theta = geometric dihedral of Xc. If all 6 ratios agree -> conforming IS the
    equilibrium (CHEAP path: reuse the fast V-only solver).
  - else recover theta* = argmin_theta E(Xc,theta) and re-check; compare theta* to dihedral.
"""
import argparse, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for cand in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(cand, "psm_jax2")):
        sys.path.insert(0, cand); break
sys.path.insert(0, os.path.join(ROOT, "compare"))     # _cpp_io
sys.path.insert(0, HERE)                              # dcs_bilayer_energy
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax, jax.numpy as jnp
import _cpp_io as io
from psm_jax2.operators import build_edge_topology, _dihedral_angles
from psm_jax2.mesh import compute_triangle_info
from psm_jax2.dcs_bending import build_face_edges
import dcs_bilayer_energy as dbe

M = np.array([[0.0, -1.0], [1.0, -1.0]])              # C++ a-form basis -> psm_jax2 basis
to_jax = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
KEYS = ["bottomstretching_aa", "bottombending_bb", "bottommixed_ab",
        "topstretching_aa", "topbending_bb", "topmixed_ab"]


def read_energies(path):
    out = {}
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2:
            try:
                out[p[0]] = float(p[-1])
            except ValueError:
                pass
    return out


def parse_htotal(folder):
    log = os.path.join(folder, "argumentparser.log")
    if os.path.exists(log):
        m = re.search(r"h_total\s+([0-9.eE+-]+)", open(log).read())
        if m:
            return float(m.group(1))
    return 5e-4


def run(case, tag, nu=0.33):
    folder = os.path.join(ROOT, "compare", f"{case}_exp")
    c = io.load_case(folder, tag)
    V, F = c["V"], c["F"]
    a_bot = jnp.asarray(to_jax(c["a_bot"])); a_top = jnp.asarray(to_jax(c["a_top"]))
    bform = jnp.asarray(to_jax(c["b_form"]))
    Xc, _ = io.read_deformed_vtp(os.path.join(folder, f"{tag}_final.vtp"))
    Xcj, Fj = jnp.asarray(Xc), jnp.asarray(F)
    t = parse_htotal(folder)
    cpp = read_energies(os.path.join(folder, f"{tag}_energies.dat"))

    edges = build_edge_topology(jnp.asarray(V), Fj)
    face_edges = build_face_edges(F, edges)
    info = compute_triangle_info(Xcj, Fj)
    theta_conf = _dihedral_angles(Xcj, edges, info.normal)

    print(f"\n===== {case}  (n_pts={V.shape[0]}, n_edges={theta_conf.shape[0]}, "
          f"h_total={t:g}, nu={nu}) =====")
    print(f"  bform_rest max |.| = {float(jnp.abs(bform).max()):.2e}  (should be ~0 for flat rest)")

    def report(theta, label):
        comp = dbe.energy_components(Xcj, theta, Fj, face_edges, a_bot, a_top, bform, 1.0, nu, t)
        print(f"  --- {label} ---")
        print(f"    {'component':22s} {'mine(E=1)':>14s} {'cpp':>14s} {'cpp/mine':>12s}")
        ratios = []
        for k in KEYS:
            mine = float(comp[k]); cval = cpp.get(k, np.nan)
            r = cval / mine if mine != 0 else np.nan
            ratios.append(r)
            print(f"    {k:22s} {mine:14.4e} {cval:14.4e} {r:12.4e}")
        ratios = np.array(ratios)
        cv = np.nanstd(ratios) / np.abs(np.nanmean(ratios))
        print(f"    => implied E (=cpp/mine): mean {np.nanmean(ratios):.4e}, CV {cv*100:.2f}%  "
              f"{'<-- FAITHFUL (constant ratio)' if cv < 0.01 else '<-- ratios disagree'}")
        # aa-only CV (theta-independent: isolates port/basis/nu)
        aa = ratios[[0, 3]]
        print(f"    aa-only (theta-free) implied E: {aa[0]:.4e}, {aa[1]:.4e}  "
              f"(spread {abs(aa[0]-aa[1])/abs(np.mean(aa))*100:.2f}%)")
        return cv

    cv_conf = report(theta_conf, "theta = conforming (dihedral of Xc)")

    # Gate 2 prep: theta* = argmin_theta E(Xc, theta) (only bending+mixed depend on theta).
    # NORMALIZE by the stretching scale (~1e-12) so the gradient tolerance is meaningful.
    if cv_conf >= 0.01:
        from scipy.optimize import minimize
        c0 = dbe.energy_components(Xcj, theta_conf, Fj, face_edges, a_bot, a_top, bform, 1.0, nu, t)
        ref = float(c0["bottomstretching_aa"] + c0["topstretching_aa"]) or 1e-12
        E = lambda th: dbe.total_energy(Xcj, th, Fj, face_edges, a_bot, a_top, bform, 1.0, nu, t) / ref
        e_t = jax.jit(E); g_t = jax.jit(jax.grad(E))
        fg = lambda th: (float(e_t(jnp.asarray(th))), np.asarray(g_t(jnp.asarray(th)), float))
        f0, g0 = fg(np.asarray(theta_conf))
        res = minimize(fg, np.asarray(theta_conf), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=8000, gtol=1e-10, ftol=1e-16))
        theta_star = jnp.asarray(res.x)
        dth = float(jnp.linalg.norm(theta_star - theta_conf) / (jnp.linalg.norm(theta_conf) + 1e-30))
        print(f"  theta* = argmin_theta: E_norm {f0:.5f} (||g||={np.linalg.norm(g0):.2e}) -> {res.fun:.5f} "
              f"in {res.nit} it; |theta*-conf|/|conf| = {dth:.3e}")
        print(f"    Gate 2: {'CONFORMING ~ equilibrium (CHEAP path)' if dth < 0.05 else 'free directors MATTER (expensive path)'}")
        report(theta_star, "theta = argmin (free-director equilibrium)")
    else:
        print("  conforming already faithful -> conforming = equilibrium (CHEAP path). Gate 2 settled.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="strip", choices=["strip", "zigzag", "both"])
    a = ap.parse_args()
    cases = [("strip", "bilayer_patch"), ("zigzag", "bilayer_zigzag")]
    for case, tag in cases:
        if a.case in (case, "both"):
            run(case, tag)
