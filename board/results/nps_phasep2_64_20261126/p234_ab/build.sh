#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/tmp/nps_partition_compiler/site:/tmp/nps_partition_onnx:/tmp/mot_system_lab_20261126_deps
export XDG_CACHE_HOME=/tmp/nps_partition_compiler/cache TORCH_HOME=/tmp/nps_partition_compiler/torch_cache
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -u build.py "$@"
