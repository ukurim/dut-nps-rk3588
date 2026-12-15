#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
old=../nps_single_r0_20261126
raw="$PWD/raw"
mkdir -p "$raw"
for stage in fixed live1 live2; do
  for clip in 1 4 15; do
    input="$old/mpp_main_h264/media/Clip_$clip.mp4"
    for policy in latency coverage; do
      arms=(late phase)
      if [[ ($clip == 4 && $stage != live2) || ($clip != 4 && $stage == live2) ]]; then arms=(phase late); fi
      for arm in "${arms[@]}"; do
        out="$raw/${stage}_${clip}_${policy}_${arm}"
        if [[ -e "$out/video_results.json" ]]; then continue; fi
        opt=(--masks 3,3)
        if [[ $policy == coverage ]]; then opt=(--cross --inflight 2 --masks 1,2); fi
        if [[ $arm == late ]]; then
          run=("$old/nps_run.sh"); opt+=(--split)
        else
          run=(./env.sh replay_phase.py)
        fi
        echo "$stage $clip $policy $arm"
        "${run[@]}" --input "$input" --out "$out" --frames 120 --phases "${stage%[12]}" "${opt[@]}" > "$out.log" 2>&1
      done
    done
  done
done
