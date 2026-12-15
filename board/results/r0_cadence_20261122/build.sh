#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
project="${RK3588_SDK_PROJECT:?set RK3588_SDK_PROJECT}"
python3 derive_track_rows.py
g++ -O3 -std=c++17 -DZ1_INPUT_SIDE=640 -I. -I"$project/include" -I../g0r0_ab_ROaBr2Bf \
    cadence.cpp track_rows.cpp "$project/src/dma_alloc.cpp" \
    $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-allocators-1.0 opencv4) \
    $(python3-config --includes --embed --ldflags) -L"$project/include" -lrknnrt -lrga -pthread -o cadence
