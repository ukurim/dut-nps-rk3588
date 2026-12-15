#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
sdk="${RK3588_SDK_PROJECT:?set RK3588_SDK_PROJECT}"
side=640
g++ -O3 -shared -fPIC -std=c++17 -DZ1_INPUT_SIDE="$side" -I"$sdk/include" -I../g0r0_ab_ROaBr2Bf frontend.cpp "$sdk/src/dma_alloc.cpp" \
        $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-allocators-1.0 opencv4) \
        $(python3-config --includes --embed --ldflags) -L"$sdk/include" -lrknnrt -lrga -pthread -o "front_$side.so"
