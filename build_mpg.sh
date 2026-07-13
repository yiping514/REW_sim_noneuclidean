#!/bin/bash
# Build the patched multi-patch-growth PSM2025 on the server (env_settings recipe).
set -e
cd ~/psm_mpg/PSM2025
source ~/miniconda3/etc/profile.d/conda.sh
conda activate smcpp_vtk38
export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
VTKDIR="$CONDA_PREFIX/lib/cmake/$(ls "$CONDA_PREFIX/lib/cmake" | grep -E '^vtk-9' | head -1)"
echo "VTK_DIR=$VTKDIR"
rm -rf build_cmake && mkdir build_cmake && cd build_cmake
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX;$CONDA_PREFIX/lib/cmake" \
  -DVTK_DIR="$VTKDIR" -DTBB_DIR="$CONDA_PREFIX/lib/cmake/TBB" > cfg.log 2>&1 \
  && echo "CONFIGURE_OK" || { echo "CONFIGURE_FAIL"; tail -25 cfg.log; exit 1; }
ninja -j"$(nproc)" shell > build.log 2>&1 \
  && echo "BUILD_OK" || { echo "BUILD_FAIL"; tail -40 build.log; exit 1; }
ls -la ../bin/shell && echo "ALL_DONE"
