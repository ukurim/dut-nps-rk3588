#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
root=$(realpath ../../../../..)
export PYTHONPATH="$root/board/results/g0_dual_r0_640:$root/board/results/full_mot_arm/python_deps:/tmp/mot_system_lab_20261126_deps:$root/host/source"
export LD_LIBRARY_PATH="$root/board/vendor_runtime" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 "$@"
