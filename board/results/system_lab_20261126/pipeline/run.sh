#!/bin/bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath "$here/../../../..")
site="${RK3588_SDK_SITE:?set RK3588_SDK_SITE}"
if [[ ! -f "$here/transpose.so" || "$here/transpose.cpp" -nt "$here/transpose.so" ]]; then
    g++ -O3 -mcpu=cortex-a76 -std=c++17 -fPIC -shared "$here/transpose.cpp" -o "$here/transpose.so"
fi
if [[ ! -d "$site/onnxruntime" || ! -d "$site/cv2" ]]; then
    site=${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}
    if [[ ! -f "$site/manifest.json" ]]; then
        /usr/bin/python3 "$here/restore_deps.py" "$site"
    fi
fi
# The vendor plugin can fail in a fresh plugin scanner. Clone a known working registry
# into the lab so the archived production registry is never updated by a run.
registry="${MOT_LAB_REGISTRY:-/tmp/mot_system_lab_20261126_gst_registry}"
if [[ ! -s "$registry" ]]; then
    seed="$root/board/results/full_mot_arm/gst_registry"
    if [[ -r /root/.cache/gstreamer-1.0/registry.aarch64.bin ]]; then
        seed=/root/.cache/gstreamer-1.0/registry.aarch64.bin
    fi
    cp "$seed" "$registry"
fi
export GST_REGISTRY="$registry" GST_REGISTRY_UPDATE=no
export LD_LIBRARY_PATH="$root/board/vendor_runtime" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$root/board/results/full_mot_arm/ultralytics_config"
export PYTHONPATH="$root/board/results/full_mot_arm/python_deps:$site:$root/host/source"
exec /usr/bin/python3 "$here/panel.py" "$@"
