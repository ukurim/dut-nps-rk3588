#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
root=$(realpath ../../..)
site="${RK3588_SDK_SITE:?set RK3588_SDK_SITE}"
exec sudo -n env GST_REGISTRY="$root/board/results/full_mot_arm/gst_registry" LD_LIBRARY_PATH="$root/board/vendor_runtime" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$site" python3 replay.py "$@"
