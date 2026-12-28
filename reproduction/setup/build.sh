#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
native=${NDR_NATIVE_PREFIX:-/tmp/ndr-py37}
python=$(realpath "${NDR_PYTHON:-/tmp/ndr-paper-cpu/bin/python}")
cmake="$native/bin/cmake"

"$cmake" -S VoxelFEM -B VoxelFEM/build-reproduction -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    -DCMAKE_CXX_FLAGS='-Wno-changes-meaning -include cstdint -Wno-error=array-bounds' \
    -DIS_SUPPORTED_-Werror-array-bounds:BOOL=OFF \
    -DCMAKE_PREFIX_PATH="$native" -DPYTHON_EXECUTABLE="$python" \
    -DCHOLMOD_INCLUDES="$native/include" -DCHOLMOD_LIBRARIES="$native/lib/libcholmod.so" \
    -DUMFPACK_INCLUDES="$native/include" -DUMFPACK_LIBRARIES="$native/lib/libumfpack.so"

"$cmake" --build VoxelFEM/build-reproduction --parallel "${NDR_BUILD_JOBS:-5}" \
    --target pyVoxelFEM mesh sparse_matrices tensors energy _parallelism py_newton_optimizer loads elastic_solid
