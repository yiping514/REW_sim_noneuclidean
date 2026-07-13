import os, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,".."))
for c in [os.path.join(ROOT,"PSM2025"),ROOT]:
    if os.path.isdir(os.path.join(c,"psm_jax2")): sys.path.insert(0,c); break
sys.path.insert(0,os.path.join(ROOT,"compare")); sys.path.insert(0,HERE)
os.environ.setdefault("JAX_ENABLE_X64","1")
import jax, jax.numpy as jnp, _cpp_io as io, dcs_bilayer_energy as dbe
from psm_jax2.operators import build_edge_topology, _dihedral_angles
from psm_jax2.mesh import compute_triangle_info
from scipy.optimize import minimize
D=os.path.join(HERE,"cpp_run_zz"); tag="bilayer_zigzag"; p=lambda s:os.path.join(D,f"{tag}_{s}.dat")
M=np.array([[0.,-1.],[1.,-1.]]); to=lambda a:np.einsum("ki,nkl,lj->nij",M,a,M)
flat=lambda s: io._read_eigen_matrix(p(s),np.float64).reshape(-1,2,2)
V=io.read_vertices(p("init_vertices")); F=io.read_faces(p("init_topo_faces")); Xc=io.read_vertices(p("final_Xc"))
sff_cpp=jnp.asarray(to(flat("final_secondff"))); Xcj,Fj=jnp.asarray(Xc),jnp.asarray(F)
edges=build_edge_topology(jnp.asarray(V),Fj); fe,signs=dbe.build_geom_topology(F,edges)
va,vb=dbe.edge_dirs(Fj,edges); info=compute_triangle_info(Xcj,Fj)
scale=float(jnp.mean(sff_cpp**2)); nE=fe.max()+1; nE=int(np.asarray(edges.edge_v0).shape[0])
def fitfor(tg,label):
    def loss(ph):
        a=0.5*tg[fe]+signs*ph[fe]; s=dbe._secondff_from_alpha(Xcj,Fj,a)
        return jnp.mean((s-sff_cpp)**2)/scale
    e=jax.jit(loss); g=jax.jit(jax.grad(loss))
    fg=lambda x:(float(e(jnp.asarray(x))),np.asarray(g(jnp.asarray(x)),float))
    r=minimize(fg,np.zeros(nE),jac=True,method="L-BFGS-B",options=dict(maxiter=15000,gtol=1e-12,ftol=1e-18))
    a=0.5*tg[fe]+signs*jnp.asarray(r.x)[fe]; s=np.asarray(dbe._secondff_from_alpha(Xcj,Fj,a))
    rel=np.sqrt(np.mean((s-np.asarray(sff_cpp))**2))/np.sqrt(np.mean(np.asarray(sff_cpp)**2))
    print(f"  {label:38s} loss(0)={fg(np.zeros(nE))[0]:.3f} loss*={r.fun:.3e} rel={rel*100:.1f}%")
for sgn in (1.0,-1.0):
    dbe._THETA_SIGN=sgn; tg=dbe.geometric_theta(Xcj,Fj,edges,va,vb); fitfor(tg,f"geometric_theta (consistent evec), s={sgn:+.0f}")
for sgn in (1.0,-1.0):
    tg=sgn*_dihedral_angles(Xcj,edges,info.normal); fitfor(tg,f"_dihedral_angles, s={sgn:+.0f}")
