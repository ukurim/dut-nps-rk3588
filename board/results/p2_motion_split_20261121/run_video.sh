#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
base="$(realpath ../../..)"
project="${RK3588_SDK_PROJECT:?set RK3588_SDK_PROJECT}"
results="$base/board/results"
registry="$results/yolo960_split_int8_Y1xCMV/latency_20261119_RY4ctS/gst_registry.DsI3o8"
for mode in "$@"; do
    model=prefix.rknn
    suffix=suffix.rknn
    if [[ "$mode" == base ]]; then
        model="$results/yolo640_z1_int8_pYSHAF/z1_p234_heads_640_int8.rknn"
        suffix=-
    fi
    sudo -n env GST_REGISTRY="$registry" LD_LIBRARY_PATH="$base/board/vendor_runtime" \
        ./video_split "$model" "$suffix" "$project/1080p60hz.mov" "$mode" 4 11 "$mode.csv" 7 \
        > "$mode.log" 2>&1
done
