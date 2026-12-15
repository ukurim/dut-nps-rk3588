#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
root=$(realpath ../../../..)
mkdir -p coverage
for phase in live1 live2; do
  for clip in 1 4 15; do
    arms=(mov h264)
    if [[ ( $clip == 4 && $phase == live1 ) || ( $clip != 4 && $phase == live2 ) ]]; then arms=(h264 mov); fi
    for arm in "${arms[@]}"; do
      input="$root/Clip_$clip.mov"
      if [[ $arm == h264 ]]; then input="$here/media/Clip_$clip.mp4"; fi
      out="$here/coverage/${phase}_${clip}_$arm"
      if [[ ! -e "$out/video_results.json" ]]; then
        echo "$phase Clip_$clip $arm coverage"
        ../nps_live.sh "$input" "$out" 120 coverage > "$out.log" 2>&1
      fi
    done
  done
done
