import os, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,".."))
for c in [os.path.join(ROOT,"PSM2025"),ROOT]:
    if os.path.isdir(os.path.join(c,"psm_jax2")): sys.path.insert(0,c); break
sys.path.insert(0,os.path.join(ROOT,"compare")); sys.path.insert(0,HERE)
os.environ.setdefault("JAX_ENABLE_X64","1")
import jax.numpy as jnp, _cpp_io as io, dcs_bilayer_energy as dbe
D=os.path.join(HERE,"cpp_run_zz"); tag="bilayer_zigzag"; p=lambda s:os.path.join(D,f"{tag}_{s}.dat")
M=np.array([[0.,-1.],[1.,-1.]]); to=lambda a:np.einsum("ki,nkl,lj->nij",M,a,M)
flat=lambda s: io._read_eigen_matrix(p(s),np.float64).reshape(-1,2,2)
F=io.read_faces(p("init_topo_faces")); Xc=io.read_vertices(p("final_Xc"))
a_bot=jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot")))); a_top=jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))))
bform=jnp.asarray(to(io.read_perface_2x2(p("init_bform"))))
sff=jnp.asarray(to(flat("final_secondff"))); fff=jnp.asarray(to(flat("final_firstff")))
cpp={q.split()[0]:float(q.split()[-1]) for q in open(p("energies")) if len(q.split())>=2}
a_cur_mine=dbe.first_fundamental_form_edgebasis(jnp.asarray(Xc),jnp.asarray(F))
print("fff_cpp vs my a_cur(Xc): max|diff|=%.2e (basis+Xc cross-check)"%float(jnp.abs(fff-a_cur_mine).max()))
Y,nu,t=1.0,0.33,5e-4; p1=0.5*Y*nu/(1-nu*nu); p2=0.5*Y/(1+nu)
sb,bb,mb=dbe._layer(fff,sff,bform,a_bot,p1,p2,t,+1.0); st,bt,mt=dbe._layer(fff,sff,bform,a_top,p1,p2,t,-1.0)
comp=dict(bottomstretching_aa=float(jnp.sum(sb)),bottombending_bb=float(jnp.sum(bb)),bottommixed_ab=float(jnp.sum(mb)),
          topstretching_aa=float(jnp.sum(st)),topbending_bb=float(jnp.sum(bt)),topmixed_ab=float(jnp.sum(mt)))
print("\n  component              mine(E=1)        cpp          cpp/mine"); R=[]
for k in ["bottomstretching_aa","bottombending_bb","bottommixed_ab","topstretching_aa","topbending_bb","topmixed_ab"]:
    r=cpp[k]/comp[k] if comp[k] else float("nan"); R.append(r); print(f"  {k:22s} {comp[k]:13.4e} {cpp[k]:13.4e} {r:10.5f}")
R=np.array(R); cv=np.nanstd(R)/abs(np.nanmean(R))
print(f"  => implied E mean {np.nanmean(R):.6f}, CV {cv*100:.4f}%  {'<== GATE 1 FORMULA PASS' if cv<0.005 else '<== mismatch'}")
