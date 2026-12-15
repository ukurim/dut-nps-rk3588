#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
old=../nps_single_r0_20261126
video="$old/mpp_main_h264/media/Clip_15.mp4"
for round in 3 4; do
    arms=(phase late)
    if [[ $round == 4 ]]; then arms=(late phase); fi
    for arm in "${arms[@]}"; do
        out="$PWD/clip15_check/${round}_$arm"
        if [[ -e "$out/video_results.json" ]]; then continue; fi
        if [[ $arm == phase ]]; then
            ./run_phase.sh "$video" "$out" 120
        else
            "$old/nps_live.sh" "$video" "$out" 120 coverage
        fi
    done
done
