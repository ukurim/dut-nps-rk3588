#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
root=$(realpath ../../../../..)
export LD_LIBRARY_PATH="$root/board/vendor_runtime"
export PYTHONPATH="$root/board/results/full_mot_arm/python_deps:/tmp/mot_system_lab_20261126_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 probe.py "$@"
