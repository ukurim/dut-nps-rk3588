#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../..")
reg=${MOT_LAB_REGISTRY:-/tmp/nps_single_r0_gst_registry_${UID}}
if [[ ! -s "$reg" ]]; then
    for seed in /root/.cache/gstreamer-1.0/registry.aarch64.bin "$root/board/results/full_mot_arm/gst_registry" "$HOME/.cache/gstreamer-1.0/registry.aarch64.bin"; do
        if [[ -r "$seed" ]]; then cp "$seed" "$reg"; break; fi
    done
fi
export GST_REGISTRY="$reg" GST_REGISTRY_UPDATE=no
script=nps_video.py
if [[ ${1:-} = motion-cost ]]; then script=nps_motion_cost.py; shift; fi
export LD_LIBRARY_PATH="$root/board/vendor_runtime" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
site=${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}
export PYTHONPATH="$root/board/results/g0_dual_r0_640:$root/board/results/full_mot_arm/python_deps:$site:$root/host/source"
exec /usr/bin/python3 "$here/$script" "$@"
