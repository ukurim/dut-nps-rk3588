#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../..")
site=${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}
if [[ ! -s "$site/manifest.json" ]]; then
    /usr/bin/python3 "$here/../system_lab_20261126/pipeline/restore_deps.py" "$site"
fi
reg=${MOT_LAB_REGISTRY:-/tmp/nps_lateboth_cost_gst_registry_${UID}}
if [[ ! -s "$reg" ]]; then
    for seed in /root/.cache/gstreamer-1.0/registry.aarch64.bin "$root/board/results/full_mot_arm/gst_registry" "$HOME/.cache/gstreamer-1.0/registry.aarch64.bin"; do
        if [[ -r "$seed" ]]; then cp "$seed" "$reg"; break; fi
    done
fi
export GST_REGISTRY="$reg" GST_REGISTRY_UPDATE=no LD_LIBRARY_PATH="$root/board/vendor_runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$root/board/results/full_mot_arm/ultralytics_config"
export PYTHONPATH="$root/board/results/full_mot_arm/python_deps:$site:$root/host/source"
exec /usr/bin/python3 "$here/panel.py" "$@"
