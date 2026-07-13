#!/bin/bash
# Strip (bilayer_patch) with the patched shell; timed for the speed compare.
cd ~/psm_mpg/run_strip_coarse || exit 1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate smcpp_vtk38
T0=$(date +%s.%N)
./shell -sim bilayer_growth -case custom -geometry rectangle -growth_type patch \
  -h_total 0.0005 -lx 0.152 -ly 0.025 -nsteps 1 -res 0.02 -tol 3e-12 \
  -growth_top 0.003 -growth_bot 0.000 -growth_angle 0.0 -ortho_coeff 0.0 \
  -patch_lx 0.120 -patch_ly 0.010 -patch_x_from_left 0.120 -patch_yc 0.0 \
  -enable_passE false -export_stl false > run.log 2>&1
RC=$?
T1=$(date +%s.%N)
echo "RUN_EXIT=$RC  CPP_WALL_S=$(echo "$T1 - $T0" | bc)" >> run.log
ls -la *_final_phi.dat *_final_secondff.dat *_energies.dat *_init_vertices.dat 2>/dev/null >> run.log
