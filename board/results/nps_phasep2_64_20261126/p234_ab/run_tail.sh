#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export NPS_P234_CORE_TRACE=1
for round in 1 2 3 4; do
    for clip in 1 4 15; do
        arms=(phase_p2 p34_on_r0)
        if (( (round % 2 == 1 && clip == 4) || (round % 2 == 0 && clip != 4) )); then
            arms=(p34_on_r0 phase_p2)
        fi
        for arm in "${arms[@]}"; do
            out="p234_ab/tail/live/${round}_${clip}_$arm"
            if [[ -s "$out/video_results.json" ]]; then continue; fi
            mkdir -p "$out"
            echo "$out"
            NPS_P234_SCHEDULE="$arm" ./env.sh p234_ab/schedule_ab.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames 120 --phases live --cross --inflight 2 --masks 1,2 > "$out/run.log" 2>&1 || { tail -25 "$out/run.log"; exit 1; }
        done
    done
done
