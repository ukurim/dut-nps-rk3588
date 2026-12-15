#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
sdk="${RK3588_SDK_PROJECT:?set RK3588_SDK_PROJECT}"
work=$(mktemp -d)
python3 - "$work/track.cpp" <<'PY'
from pathlib import Path
import sys
s=Path('../r0_cadence_20261122/track_rows.cpp').read_text()
for old,new in [
 ('config.gmc_method != "sparseOptFlow"))','config.gmc_method != "sparseOptFlow" && config.gmc_method != "external"))'),
 ('const auto warp = config.gmc_method == "none"', '''if (config.gmc_method == "external" && (frame.type() != CV_64FC1 || frame.rows != 2 || frame.cols != 3 || !cv::checkRange(frame)))
            throw std::invalid_argument("Expected a finite external 2x3 affine");
        const auto warp = config.gmc_method == "external" ? cv::Matx23d(frame) : config.gmc_method == "none"''')]:
    assert s.count(old)==1,old
    s=s.replace(old,new)
Path(sys.argv[1]).write_text(s)
PY
g++ -O3 -shared -fPIC -std=c++17 -DZ1_INPUT_SIDE=640 -I../r0_cadence_20261122 -I"$sdk/include" -I../g0r0_ab_ROaBr2Bf native.cpp "$work/track.cpp" "$sdk/src/dma_alloc.cpp" \
   $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-allocators-1.0 opencv4) \
   $(python3-config --includes --embed --ldflags) -L"$sdk/include" -lrknnrt -lrga -pthread -o "$work/capture_track_early.so"
mv -- "$work/capture_track_early.so" capture_track_early.so
