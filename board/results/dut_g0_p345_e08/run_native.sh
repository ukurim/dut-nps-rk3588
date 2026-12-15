#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
results=$(dirname "$here")
video=${1:?1280x720 H.264 MP4}
out=${2:?output JSON}
frames=${3:-100}
phase=${4:-live}
exec "$here/env.sh" --exec "$here/dut_native" \
  "$results/lk_rescue_cpu_640/build/board/results/g0_dual_r0_640/capture_track_early.so" \
  "$results/nps_lateboth64_cost_20261126/full_motion_fast.so" "$here" \
  "$video" "$out" "$frames" "$phase"
