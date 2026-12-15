#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mode=${1:?expected fixed, clean or trace}
case "$mode" in
  fixed) rounds=(1); phase=fixed ;;
  clean|trace) rounds=(1 2); phase=live ;;
  *) exit 2 ;;
esac
root="flow_ab/$mode"
candidate=guarded
if [[ ${2:-} == --tile ]]; then
  candidate=tile
  root="flow_ab/tile_$mode"
fi
mkdir -p "$root"
for round in "${rounds[@]}"; do
  for clip in 1 4 15; do
    arms=(original "$candidate")
    if [[ ($clip == 4 && $round == 1) || ($clip != 4 && $round == 2) ]]; then arms=("$candidate" original); fi
    for arm in "${arms[@]}"; do
      out="$root/${round}_${clip}_$arm"
      if [[ -f "$out/video_results.json" ]]; then continue; fi
      unset NPS_FLOW_NO_ERROR NPS_FLOW_TILE NPS_FLOW_METRICS NPS_FLOW_FIXED NPS_FLOW_COMPARE
      if [[ $arm == guarded ]]; then export NPS_FLOW_NO_ERROR=1; fi
      if [[ $arm == tile ]]; then export NPS_FLOW_TILE=1; fi
      if [[ $mode != clean ]]; then export NPS_FLOW_METRICS=1; fi
      if [[ $mode == fixed ]]; then
        export NPS_FLOW_FIXED=1
        if [[ $arm != original ]]; then export NPS_FLOW_COMPARE=1; fi
      fi
      echo "$mode $round $clip $arm"
      ./env.sh flow_ab/replay_flow.py --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" --out "$out" --frames 120 --phases "$phase" --masks 1,2 --cross --inflight 2 > "$out.log" 2>&1
    done
  done
done
