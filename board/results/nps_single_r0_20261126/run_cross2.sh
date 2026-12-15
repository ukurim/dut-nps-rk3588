#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../../..)
phase=${1:?fixed or live}
round=${2:-1}
mkdir -p runs
for clip in 1 4 15 34; do
  input="$root/Clip_$clip.mov"
  if [[ $clip == 34 ]]; then input="$PWD/media/Clip_34.mov"; fi
  arms=(hybrid2 cross2)
  if (( (clip+round)%2 == 0 )); then arms=(cross2 hybrid2); fi
  for arm in "${arms[@]}"; do
    opt=(--cross --inflight 2 --masks 1,2)
    if [[ "$arm" == hybrid2 ]]; then opt+=(--split); fi
    out="runs/${phase}_${round}_${clip}_$arm"
    if [[ ! -e "$out/video_results.json" ]]; then
      echo "$out"
      ./nps_run.sh --input "$input" --frames 120 --out "$out" --phases "$phase" "${opt[@]}" >"$out.log" 2>&1
    fi
  done
done
