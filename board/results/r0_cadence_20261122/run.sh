#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
base=$(realpath ../../..)
project="${RK3588_SDK_PROJECT:?set RK3588_SDK_PROJECT}"
cpu=../g0r0_single_ab_N2Y7iJnn
site="$project/build/model_prepare/venv/lib/python3.8/site-packages"
registry="$base/board/results/yolo960_split_int8_Y1xCMV/latency_20261119_RY4ctS/gst_registry.DsI3o8"
g0=../yolo640_z1_int8_pYSHAF/z1_p234_heads_640_int8.rknn
for spec in "$@"; do
  IFS=: read -r seq mode pace <<< "$spec"
  out="${seq}_${mode}_${pace}"
  video="../p2_residual_quality_20261121/$seq.mp4"
  duration=4
  if [[ $seq == generic ]]; then video=../p2_30hz_20261121/input30.mp4; duration=11; fi
  if ! sudo -n env GST_REGISTRY="$registry" LD_LIBRARY_PATH="$base/board/vendor_runtime" \
    PYTHONPATH="$cpu:$site" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
    ./cadence "$g0" "$cpu/single_view.onnx" "$video" "$duration" "$mode" "$pace" "$out" >"$out.log" 2>&1; then
    cat "$out.log"
    exit 1
  fi
  wc -l "$out.csv"
done
