#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD/pyramid_ab/spans"
mkdir -p "$root"
for round in 1 2; do
  for clip in 1 4 15; do
    out="$root/${round}_${clip}"
    if [[ -f "$out/video_results.json" ]]; then continue; fi
    env LD_PRELOAD="$PWD/pyramid_ab/stages.so" NPS_PYR_TRACE=1 NPS_PYR_SPANS="$out.csv" ./env.sh pyramid_ab/replay_pyramid.py \
      --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" --out "$out" --frames 120 --phases live --masks 1,2 --cross --inflight 2 > "$out.log" 2>&1
  done
done
