#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
bash ../system_lab_20261126/runtime_bridge/impl/env.sh "$here/verify_g0.py" > verify_mixed_final.log 2>&1
for geometry in reference fast; do
    dir=mixed_$geometry
    if [[ $geometry = fast ]]; then export NPS_FULL_FAST_AFFINE=1; else unset NPS_FULL_FAST_AFFINE; fi
    ./run_panel.sh --out "$dir" --arms current lateboth --clips 39 87 --frames 90 --rounds 2 --fixed-workload > "$dir.log" 2>&1
done
