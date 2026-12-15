#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BODY_STATS=1
output=pyramid_spike
probe=stages_body.so
rounds=(1 2 3 4 5 6)
if [[ ${1:-} == nested ]]; then
    output=pyramid_spike_nested
    probe=stages_body_nested.so
    rounds=(1 2 3 4)
fi
for round in "${rounds[@]}"; do
    clip=1
    frames=309
    case "$round" in 3|6) clip=4; frames=240 ;; esac
    out="p234_ab/$output/${round}_${clip}"
    if [[ -s "$out/video_results.json" ]]; then continue; fi
    mkdir -p "$out"
    echo "$out"
    env LD_PRELOAD="$PWD/pyramid_ab/$probe" NPS_PYR_SPANS="$PWD/$out/operations.csv" \
        ./env.sh p234_ab/schedule_ab.py \
        --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
        --out "$out" --frames "$frames" --phases live --cross --inflight 2 --masks 1,2 > "$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
done
