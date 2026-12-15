#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1
phase=${1:?expected fixed or live}
case "$phase" in
    fixed) rounds=(1) ;;
    live) rounds=(1 2) ;;
    *) exit 2 ;;
esac
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        frames=120
        if [[ $phase == live ]]; then
            case "$clip" in
                1) frames=309 ;;
                4) frames=240 ;;
            esac
        fi
        arms=(parallel serial)
        if (( (round % 2 == 1 && clip == 4) || (round % 2 == 0 && clip != 4) )); then
            arms=(serial parallel)
        fi
        for arm in "${arms[@]}"; do
            out="p234_ab/pyramid_serial/$phase/${round}_${clip}_$arm"
            if [[ -s "$out/video_results.json" ]]; then continue; fi
            mkdir -p "$out"
            echo "$out"
            mode=()
            if [[ $arm == serial ]]; then mode=(NPS_PYR_BUILD_SERIAL=1); fi
            env -u NPS_PYR_BUILD_SERIAL -u NPS_PYR_BASE_SERIAL -u NPS_PYR_SPANS \
                LD_PRELOAD="$PWD/pyramid_ab/pyramid_serial.so" "${mode[@]}" ./env.sh p234_ab/schedule_ab.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames "$frames" --phases "$phase" --cross --inflight 2 --masks 1,2 \
                > "$out/run.log" 2>&1 || { tail -25 "$out/run.log"; exit 1; }
        done
    done
done
