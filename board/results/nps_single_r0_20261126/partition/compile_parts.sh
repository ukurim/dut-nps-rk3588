#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/tmp/nps_partition_compiler/site:/tmp/nps_partition_onnx:/tmp/mot_system_lab_20261126_deps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/nps_partition_compiler/cache TORCH_HOME=/tmp/nps_partition_compiler/torch_cache
exec /usr/bin/python3 -u compile_parts.py
