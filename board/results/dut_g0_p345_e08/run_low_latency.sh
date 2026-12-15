#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
video=${1:?H.264 MP4}
out=${2:?output JSON}
frames=${3:-100}
exec "$here/env.sh" "$here/replay_dut.py" --video "$video" --out "$out" --frames "$frames" \
  --split --mask 2 --cross --optimize rgb output dfl \
  --partition "$here/partition_p3_p45" --early-encode --warm-workers
