#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BUILD_SERIAL=1
phase=${1:?expected fixed or live}
variant=${2:-stripes}
case "$variant" in
    stripes) output=fixed_gmc; probe=gmc_fixed.so; live_rounds=(1 2 3) ;;
    chunks) output=chunk_gmc; probe=gmc_chunks.so; live_rounds=(1 2 3) ;;
    *) exit 2 ;;
esac
case "$phase" in
    fixed) rounds=(1) ;;
    live) rounds=("${live_rounds[@]}") ;;
    *) exit 2 ;;
esac
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        frames=120
        if [[ $phase == live ]]; then
            case "$clip" in
                1) frames=309 ;;
                4) frames=240 ;;
            esac
        fi
        arms=(baseline fixed_workers)
        if (( (round % 2 == 1 && clip == 4) || (round % 2 == 0 && clip != 4) )); then
            arms=(fixed_workers baseline)
        fi
        for arm in "${arms[@]}"; do
            out="p234_ab/$output/$phase/${round}_${clip}_$arm"
            if [[ -s "$out/video_results.json" && -s "$out/gmc_dispatch.json" ]]; then continue; fi
            if [[ -s "$out/video_results.json" ]]; then
                echo "Missing dispatch data for $out; move the incomplete output before retrying" >&2
                exit 1
            fi
            mkdir -p "$out"
            echo "$out"
            mode=()
            if [[ $arm == fixed_workers ]]; then
                mode=(NPS_GMC_FIXED_STRIPES=1)
            fi
            env -u NPS_GMC_FIXED_STRIPES -u NPS_MOTION_PAR_SPANS -u NPS_PYR_SPANS \
                LD_PRELOAD="$PWD/pyramid_ab/$probe" "${mode[@]}" ./env.sh p234_ab/gmc_replay.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames "$frames" --phases "$phase" --cross --inflight 2 --masks 1,2 \
                > "$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
        done
    done
done
