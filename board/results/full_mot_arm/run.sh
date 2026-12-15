#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
root=$(realpath ../../..)
site="${RK3588_SDK_SITE:?set RK3588_SDK_SITE}"
exec sudo -n env GST_REGISTRY="$PWD/gst_registry" LD_LIBRARY_PATH="$root/board/vendor_runtime" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR="$PWD/ultralytics_config" \
    PYTHONPATH="$PWD/python_deps:$site:$root/host/source" python3 full.py "$@"
