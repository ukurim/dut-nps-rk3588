#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
phase=${1:?expected fixed or live}
case "$phase" in
    fixed) rounds=(1) ;;
    live) rounds=(1 2 3 4) ;;
    *) exit 2 ;;
esac
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        arms=(baseline early)
        if (( (round % 2 == 1 && clip == 4) || (round % 2 == 0 && clip != 4) )); then
            arms=(early baseline)
        fi
        for arm in "${arms[@]}"; do
            out="p234_ab/early_encode/$phase/${round}_${clip}_$arm"
            if [[ -s "$out/video_results.json" ]]; then continue; fi
            mkdir -p "$out"
            echo "$out"
            NPS_ENCODE_AB="$arm" ./env.sh p234_ab/early_encode.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames 120 --phases "$phase" --cross --inflight 2 --masks 1,2 \
                > "$out/run.log" 2>&1 || { tail -25 "$out/run.log"; exit 1; }
        done
    done
done
