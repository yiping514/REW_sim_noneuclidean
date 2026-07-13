"""Can my secondFF(Xc, phi) machinery reproduce the C++ secondFF dump for SOME phi?
If yes (loss->0) the machinery (theta_geom, signs, secondFF formula) is faithful and the
warm-start 0.858x is a solver/landscape issue. If no, the machinery has a convention bug."""
import os, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,".."))
for c in [os.path.join(ROOT,"PSM2025"),ROOT]:
    if os.path.isdir(os.path.join(c,"psm_jax2")): sys.path.insert(0,c); break
sys.path.insert(0,os.path.join(ROOT,"compare")); sys.path.insert(0,HERE)
os.environ.setdefault("JAX_ENABLE_X64","1")
import jax, jax.numpy as jnp, _cpp_io as io, dcs_bilayer_energy as dbe
from psm_jax2.operators import build_edge_topology
from scipy.optimize import minimize
D=os.path.join(HERE,"cpp_run_zz"); tag="bilayer_zigzag"; p=lambda s:os.path.join(D,f"{tag}_{s}.dat")
M=np.array([[0.,-1.],[1.,-1.]]); to=lambda a:np.einsum("ki,nkl,lj->nij",M,a,M)
flat=lambda s: io._read_eigen_matrix(p(s),np.float64).reshape(-1,2,2)
V=io.read_vertices(p("init_vertices")); F=io.read_faces(p("init_topo_faces")); Xc=io.read_vertices(p("final_Xc"))
sff_cpp=jnp.asarray(to(flat("final_secondff")))
Xcj,Fj=jnp.asarray(Xc),jnp.asarray(F); edges=build_edge_topology(jnp.asarray(V),Fj)
fe,signs=dbe.build_geom_topology(F,edges); va,vb=dbe.edge_dirs(Fj,edges); tg=dbe.geometric_theta(Xcj,Fj,edges,va,vb)
nE=tg.shape[0]; scale=float(jnp.mean(sff_cpp**2))
def loss(ph):
    a=0.5*tg[fe]+signs*ph[fe]; s=dbe._secondff_from_alpha(Xcj,Fj,a)
    return jnp.mean((s-sff_cpp)**2)/scale
e=jax.jit(loss); g=jax.jit(jax.grad(loss))
fg=lambda x:(float(e(jnp.asarray(x))),np.asarray(g(jnp.asarray(x)),float))
print("loss(phi=0) =",fg(np.zeros(nE))[0])
res=minimize(fg,np.zeros(nE),jac=True,method="L-BFGS-B",options=dict(maxiter=20000,gtol=1e-12,ftol=1e-18))
phf=res.x
print(f"loss(phi*) = {res.fun:.3e}  nit={res.nit}  phi* rms={np.sqrt(np.mean(phf**2)):.4f}")
print(f"  => {'MACHINERY FAITHFUL (can match C++ secondFF)' if res.fun<1e-4 else 'MACHINERY BUG (cannot match even with best phi)'}")
# also report relative secondFF error
a=0.5*tg[fe]+signs*jnp.asarray(phf)[fe]; s=np.asarray(dbe._secondff_from_alpha(Xcj,Fj,a))
rel=np.sqrt(np.mean((s-np.asarray(sff_cpp))**2))/np.sqrt(np.mean(np.asarray(sff_cpp)**2))
print(f"  relative secondFF RMS error at phi* = {rel*100:.2f}%")
