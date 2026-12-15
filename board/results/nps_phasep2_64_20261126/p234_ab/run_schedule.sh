#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
phase=${1:?expected fixed or live}
case "$phase" in
    fixed) rounds=(1) ;;
    live) rounds=(1 2) ;;
    *) exit 2 ;;
esac
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        arms=(mono auto p2_on_rgb p34_on_rgb)
        if [[ $phase == live ]] && (( (round == 1 && clip == 4) || (round == 2 && clip != 4) )); then
            arms=(p34_on_rgb p2_on_rgb auto mono)
        fi
        for arm in "${arms[@]}"; do
            mask=1,2
            if [[ $arm == auto ]]; then mask=1,3; fi
            out="p234_ab/schedule/$phase/${round}_${clip}_$arm"
            if [[ -s "$out/video_results.json" ]]; then continue; fi
            mkdir -p "$out"
            echo "$out"
            NPS_P234_SCHEDULE="$arm" ./env.sh p234_ab/schedule_ab.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames 120 --phases "$phase" --cross --inflight 2 --masks "$mask" > "$out/run.log" 2>&1 || { tail -25 "$out/run.log"; exit 1; }
        done
    done
done
