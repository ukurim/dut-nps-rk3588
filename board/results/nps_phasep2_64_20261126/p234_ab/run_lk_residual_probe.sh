#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BUILD_SERIAL=1 NPS_PYR_BODY_STATS=1
for round in 1 2 3; do
    for clip in 1 4; do
        frames=309
        if [[ $clip == 4 ]]; then frames=240; fi
        out="p234_ab/lk_residual_probe/${round}_${clip}"
        if [[ -s "$out/video_results.json" ]]; then continue; fi
        mkdir -p "$out"
        echo "$out"
        env LD_PRELOAD="$PWD/pyramid_ab/motion_parallel_probe.so" NPS_MOTION_PAR_SPANS="$PWD/$out/operations.csv" \
            ./env.sh p234_ab/schedule_ab.py \
            --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
            --out "$out" --frames "$frames" --phases live --cross --inflight 2 --masks 1,2 \
            > "$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
    done
done
