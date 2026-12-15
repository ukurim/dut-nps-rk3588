#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../..")
# Work with the archived capture libraries and the pinned board Python wheels.
export GST_REGISTRY="${DUT_GST_REGISTRY:-/tmp/dut_gst_registry_${UID}}"
if [[ ! -s "$GST_REGISTRY" ]]; then cp "$root/board/results/full_mot_arm/gst_registry" "$GST_REGISTRY"; fi
export GST_REGISTRY_UPDATE=no OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$root/board/vendor_runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$here:$here/../nps_single_r0_20261126:$here/../nps_lateboth64_cost_20261126:$here/../g0_dual_r0_640:$here/../full_mot_arm/python_deps:${DUT_PY_DEPS:-/tmp/mot_system_lab_20261126_deps}:$root/host/source"
if [[ "${1:-}" == --exec ]]; then shift; exec "$@"; fi
exec /usr/bin/python3 "$@"
