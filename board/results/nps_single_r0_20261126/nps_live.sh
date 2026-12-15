#!/usr/bin/env bash
set -eu
if (( $# < 2 || $# > 4 )); then
    echo "Usage: nps_live.sh VIDEO RESULT_DIR [SOURCE_FRAMES] [latency|coverage]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
input=$1
output=$2
frames=${3:-}
profile=${4:-latency}
if [[ -z "$frames" ]]; then
    frames=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$input")
    if [[ ! "$frames" =~ ^[1-9][0-9]*$ ]]; then
        frames=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$input")
    fi
fi
if [[ ! "$frames" =~ ^[1-9][0-9]*$ ]]; then echo "Expected a positive number of source frames" >&2; exit 2; fi
case "$profile" in
    latency) args=(--masks 3,3 --split) ;;
    coverage) args=(--masks 1,2 --split --cross --inflight 2) ;;
    *) echo "Choose latency or coverage" >&2; exit 2 ;;
esac
exec "$here/nps_run.sh" --input "$input" --out "$output" --frames "$frames" --phases live "${args[@]}"
