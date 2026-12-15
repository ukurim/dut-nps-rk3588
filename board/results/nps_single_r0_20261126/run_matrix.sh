#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../../..)
phase=${1:?motion, fixed or live}
round=${2:-1}
mkdir -p runs
if [[ $phase == motion ]]; then
  for clip in 1 4 15; do
    out="runs/motion_${clip}"
    if [[ ! -e "$out/motion_result.json" ]]; then
      ./nps_run.sh motion-cost --input "$root/Clip_$clip.mov" --frames 120 --out "$out" >"runs/motion_${clip}.log" 2>&1
    fi
  done
  exit
fi
for clip in 1 4 15 34; do
  input="$root/Clip_$clip.mov"
  if [[ $clip == 34 ]]; then input="$PWD/media/Clip_34.mov"; fi
  if (( (clip+round)%3 == 0 )); then arms=(mono split cross); elif (( (clip+round)%3 == 1 )); then arms=(split cross mono); else arms=(cross mono split); fi
  if (( round%2 == 0 )); then arms=("${arms[2]}" "${arms[1]}" "${arms[0]}"); fi
  for arm in "${arms[@]}"; do
    opt=()
    case "$arm" in
      mono) mask=3,3 ;;
      split) mask=3,3; opt=(--split) ;;
      cross) mask=1,2; opt=(--cross) ;;
    esac
    out="runs/${phase}_${round}_${clip}_$arm"
    if [[ ! -e "$out/video_results.json" ]]; then
      echo "$out"
      ./nps_run.sh --input "$input" --frames 120 --out "$out" --masks "$mask" --phases "$phase" "${opt[@]}" >"$out.log" 2>&1
    fi
  done
done
