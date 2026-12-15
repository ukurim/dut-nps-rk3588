#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
setname=${1:?expected diag, fixed, clean or bound_diag}
case "$setname" in
    diag) first=current; second=trace; phase=live; rounds=(1 2) ;;
    fixed) first=current; second=bound; phase=fixed; rounds=(1) ;;
    clean) first=current; second=bound; phase=live; rounds=(1 2 3 4) ;;
    bound_diag) first=trace; second=bound_trace; phase=live; rounds=(1) ;;
    *) exit 2 ;;
esac
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        arms=("$first" "$second")
        if [[ ($((round % 2)) == 1 && $clip == 4) || ($((round % 2)) == 0 && $clip != 4) ]]; then arms=("$second" "$first"); fi
        for arm in "${arms[@]}"; do
            dest="rear_io/$setname/${round}_${clip}_$arm"
            mkdir -p "$dest"
            if [[ -s "$dest/video_results.json" ]]; then continue; fi
            echo "$dest"
            NPS_REAR_IO="$arm" ./env.sh rear_io/replay_io.py --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" --out "$dest" --frames 120 --phases "$phase" --cross --inflight 2 --masks 1,2 > "$dest/run.log" 2>&1 || { tail -30 "$dest/run.log"; exit 1; }
        done
    done
done
