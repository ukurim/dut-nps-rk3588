#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source="$here/decode_probe/video03_h264.mp4"
target=${1:?output MP4}
repeats=${2:-12}
list=$(mktemp)
trap 'rm -f "$list"' EXIT
for ((i=0; i<repeats; i++)); do printf "file '%s'\n" "$source" >> "$list"; done
ffmpeg -nostdin -hide_banner -loglevel error -n -f concat -safe 0 -i "$list" -map 0:v:0 -c copy "$target"
