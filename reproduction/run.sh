#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

method=$1
run_id=$2
shift 2
log_dir="$root/reproduction/runs"
artifacts="$root/reproduction/artifacts"
python=${NDR_PYTHON:-/tmp/ndr-paper-cpu/bin/python}

case "$method" in
    oc) entry=training/train_voxelfem.py ;;
    endr) entry=training/train_xdg.py ;;
    *) echo "Expected oc or endr, got $method" >&2; exit 2 ;;
esac

export NDR_LOG_DIR="$artifacts"
export PYTHONPATH="$root/VoxelFEM/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export MESHFEM_NUM_THREADS=${MESHFEM_NUM_THREADS:-2}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ndr-matplotlib}
mkdir -p "$log_dir" "$artifacts"/{images,loss,densities}/{gt,ff} "$artifacts/weights/ff"

run_log="$log_dir/$run_id.log"
if [[ -e "$run_log" ]]; then
    echo "Choose a new run ID. $run_log already exists." >&2
    exit 2
fi

{
    printf 'Command'
    printf ' %q' "$python" "$entry" --jid "$run_id" "$@"
    printf '\n'
    printf 'OMP_NUM_THREADS=%s OPENBLAS_NUM_THREADS=%s MKL_NUM_THREADS=%s MESHFEM_NUM_THREADS=%s\n' \
        "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$MESHFEM_NUM_THREADS"
    /usr/bin/time -v "$python" -u "$entry" --jid "$run_id" "$@"
} > "$run_log" 2>&1
