#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(realpath ../../..)
phase=${1:?fixed or live}
round=${2:-1}
clips=(1 4 15 34)
if (( round%2 == 0 )); then clips=(34 15 4 1); fi
for clip in "${clips[@]}"; do
    input="$root/Clip_$clip.mov"
    if [[ $clip == 34 ]]; then input="$PWD/media/Clip_34.mov"; fi
    out="runs/${phase}_${round}_${clip}_priority"
    if [[ ! -e "$out/video_results.json" ]]; then
      echo "$out"
      ./nps_run.sh --input "$input" --frames 120 --out "$out" --phases "$phase" --cross --split --inflight 2 --masks 1,2 --prioritize-current >"$out.log" 2>&1
    fi
done
