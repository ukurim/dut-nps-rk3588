#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
root=$(realpath ../../../..)
mkdir -p raw
export GST_REGISTRY="${MOT_LAB_REGISTRY:-/tmp/nps_single_r0_gst_registry_${UID}}"
if [[ ! -s "$GST_REGISTRY" ]]; then cp "$root/board/results/full_mot_arm/gst_registry" "$GST_REGISTRY"; fi
export GST_REGISTRY_UPDATE=no
export LD_LIBRARY_PATH="$root/board/vendor_runtime"
export PYTHONPATH="$root/board/results/full_mot_arm/python_deps:${MOT_PROFILE_DEPS:-/tmp/mot_system_lab_20261126_deps}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -e pixels.json ]]; then /usr/bin/python3 pixel_check.py > raw/pixels.log 2>&1; fi
for phase in fixed live1 live2; do
 for clip in 1 4 15; do
  arms=(mov h264)
  if [[ ( $clip == 4 && $phase != live2 ) || ( $clip != 4 && $phase == live2 ) ]]; then arms=(h264 mov); fi
  for arm in "${arms[@]}"; do
   input="$root/Clip_$clip.mov"; [[ $arm != h264 ]] || input="$here/media/Clip_$clip.mp4"
   out="$here/raw/${phase}_${clip}_$arm"
   if [[ ! -e "$out/video_results.json" ]]; then
     echo "$phase Clip_$clip $arm"
     ../nps_run.sh --input "$input" --out "$out" --frames 120 --phases "${phase%[12]}" --masks 3,3 --split > "$out.log" 2>&1
   fi
  done
 done
done
