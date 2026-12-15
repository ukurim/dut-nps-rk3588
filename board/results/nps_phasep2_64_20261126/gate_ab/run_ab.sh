#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
data=../nps_single_r0_20261126/mpp_main_h264/media
root=gate_ab/raw
stages=(fixed live1 live2)
export PHASE_GATE_TRACE=1
if [[ ${1:-} == --clean ]]; then
  root=gate_ab/raw_clean
  stages=(live1 live2)
  export PHASE_GATE_TRACE=0
fi
mkdir -p "$root"
for stage in "${stages[@]}"; do
  for clip in 1 4 15; do
    arms=(original external)
    if [[ ($clip == 4 && $stage != live2) || ($clip != 4 && $stage == live2) ]]; then arms=(external original); fi
    for arm in "${arms[@]}"; do
      dest="$root/${stage}_${clip}_${arm}"
      if [[ -f "$dest/video_results.json" ]]; then continue; fi
      echo "$stage $clip $arm"
      PHASE_GATE_ARM="$arm" ./env.sh gate_ab/replay_gate.py --input "$data/Clip_$clip.mp4" --out "$dest" --frames 120 --phases "${stage%[12]}" --cross --inflight 2 --masks 1,2 > "$dest.log" 2>&1
    done
  done
done
