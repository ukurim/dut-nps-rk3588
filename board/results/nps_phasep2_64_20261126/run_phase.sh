#!/usr/bin/env bash
set -eu
if (( $# < 2 || $# > 3 )); then
    echo "Usage: run_phase.sh VIDEO RESULT_DIR [SOURCE_FRAMES]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
frames=${3:-}
if [[ -z "$frames" ]]; then
    frames=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$1")
fi
if [[ ! "$frames" =~ ^[1-9][0-9]*$ ]]; then
    echo "Provide a positive source frame count for this video" >&2
    exit 2
fi
exec "$here/env.sh" "$here/replay_phase.py" --input "$1" --out "$2" --frames "$frames" --phases live --masks 1,2 --cross --inflight 2
