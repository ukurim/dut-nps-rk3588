#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mode=${1:?use fixed, trace or clean}
case "$mode" in
  fixed) rounds=(1); phase=fixed ;;
  trace|clean) rounds=(1 2); phase=live ;;
  *) exit 2 ;;
esac
root="pyramid_ab/$mode"
compare=(stock alias)
if [[ ${2:-} == --level0 ]]; then
  root="pyramid_ab/level0_$mode"
  compare=(native serial)
fi
mkdir -p "$root"
for round in "${rounds[@]}"; do
  for clip in 1 4 15; do
    arms=("${compare[@]}")
    if [[ ($clip == 4 && $round == 1) || ($clip != 4 && $round == 2) ]]; then arms=("${compare[1]}" "${compare[0]}"); fi
    for arm in "${arms[@]}"; do
      dest="$root/${round}_${clip}_${arm}"
      if [[ -f "$dest/video_results.json" ]]; then continue; fi
      unset NPS_PYR_ALIAS NPS_PYR_TRACE NPS_PYR_VERIFY NPS_PYR_HASH NPS_PYR_BASE_SERIAL
      extra=()
      if [[ $arm == alias ]]; then export NPS_PYR_ALIAS=1; fi
      if [[ ${2:-} == --level0 ]]; then
        export NPS_PYR_ALIAS=1
        extra=(LD_PRELOAD="$PWD/pyramid_ab/stages.so")
        if [[ $arm == serial ]]; then export NPS_PYR_BASE_SERIAL=1; fi
      fi
      if [[ $mode != clean ]]; then export NPS_PYR_TRACE=1; fi
      if [[ $mode == fixed ]]; then
        export NPS_PYR_HASH=1
        if [[ $arm == alias || $arm == serial ]]; then export NPS_PYR_VERIFY=1; fi
      fi
      echo "$mode $round $clip $arm"
      env "${extra[@]}" ./env.sh pyramid_ab/replay_pyramid.py --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" --out "$dest" --frames 120 --phases "$phase" --cross --inflight 2 --masks 1,2 > "$dest.log" 2>&1
    done
  done
done
