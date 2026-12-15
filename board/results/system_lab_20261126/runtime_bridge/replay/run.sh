#!/usr/bin/env bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath "$here/../../../../..")
site="${RK3588_SDK_SITE:?set RK3588_SDK_SITE}"
if [[ ! -d "$site/onnxruntime" || ! -d "$site/cv2" ]]; then
    site=${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}
    if [[ ! -s "$site/manifest.json" ]]; then /usr/bin/python3 "$here/../../pipeline/restore_deps.py" "$site"; fi
fi
registry=${MOT_LAB_REGISTRY:-/tmp/mot_system_lab_20261126_gst_registry}
if [[ ! -s "$registry" ]]; then
    seed="$root/board/results/full_mot_arm/gst_registry"
    if [[ -r /root/.cache/gstreamer-1.0/registry.aarch64.bin ]]; then seed=/root/.cache/gstreamer-1.0/registry.aarch64.bin; fi
    cp "$seed" "$registry"
fi
export GST_REGISTRY="$registry" GST_REGISTRY_UPDATE=no LD_LIBRARY_PATH="$root/board/vendor_runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$root/board/results/full_mot_arm/ultralytics_config"
export PYTHONPATH="$root/board/results/full_mot_arm/python_deps:$site:$root/host/source"
exec /usr/bin/python3 "$here/run_bridge.py" "$@"
