#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export NPS_REAR_IO=bound
for round in 1 2 3 4; do
    for clip in 1 4 15; do
        masks=(1,1 1,2)
        if (( (round % 2 == 1 && clip == 4) || (round % 2 == 0 && clip != 4) )); then
            masks=(1,2 1,1)
        fi
        for mask in "${masks[@]}"; do
            out="rear_io/core_ab/raw/${round}_${clip}_${mask/,/_}"
            if [[ -s "$out/video_results.json" ]]; then continue; fi
            mkdir -p "$out"
            echo "$out"
            ./env.sh rear_io/replay_io.py --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames 120 --phases live --cross --inflight 2 --masks "$mask" > "$out/run.log" 2>&1 || { tail -20 "$out/run.log"; exit 1; }
        done
    done
done
