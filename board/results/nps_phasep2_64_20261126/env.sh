#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../..")
export GST_REGISTRY="${MOT_LAB_REGISTRY:-/tmp/nps_single_r0_gst_registry_${UID}}"
if [[ ! -s "$GST_REGISTRY" ]]; then cp "$root/board/results/full_mot_arm/gst_registry" "$GST_REGISTRY"; fi
export GST_REGISTRY_UPDATE=no LD_LIBRARY_PATH="$root/board/vendor_runtime" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here:$here/../nps_single_r0_20261126:$here/../nps_lateboth64_cost_20261126:$here/../g0_dual_r0_640:$here/../full_mot_arm/python_deps:${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}:$root/host/source"
exec /usr/bin/python3 "$@"
