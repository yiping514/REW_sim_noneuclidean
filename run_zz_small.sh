#!/bin/bash
# Reproduce the zigzag bilayer_growth (coarser res for speed) and dump phi_c + Xc + energies.
cd ~/psm_mpg/run_zz || exit 1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate smcpp_vtk38
./shell -sim bilayer_growth -case custom -geometry rectangle -growth_type zigzag \
  -h_total 0.0005 -lx 0.13 -ly 0.16 -nsteps 1 -res 0.02 -tol 3e-12 \
  -zigzag_N 10 -zigzag_alpha_deg 9.13 \
  -zigzag_gbot_list 0,0,0,0,0,0,0,0,0,0 \
  -zigzag_gtop_list 0.003,0.003,0.003,0.003,0.003,0.003,0.003,0.003,0.003,0.003 \
  -zigzag_lv_mm 140 -zigzag_offset_dx_mm 0 -zigzag_offset_dy_mm 30 \
  -zigzag_ortho_list 0,0,0,0,0,0,0,0,0,0 \
  -zigzag_profile_mode center_peak -zigzag_top_end_ratio 0.4 -zigzag_top_profile_power 2.0 \
  -zigzag_w_mm 10 -growth_top 0.001 -growth_bot -0.001 \
  -enable_passE false -export_stl false > run.log 2>&1
echo "RUN_EXIT=$?" >> run.log
echo "=== dumped files ===" >> run.log
ls -la *_final_phi.dat *_final_Xc.dat *_energies.dat *_init_vertices.dat *_init_aform_bot.dat 2>/dev/null >> run.log
