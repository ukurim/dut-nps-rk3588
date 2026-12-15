#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p micro
for size in 1920x1080 1280x960; do
  for rnd in 1 2; do
    arms=(stock alias)
    if [[ "$rnd" == 2 ]]; then arms=(alias stock); fi
    for arm in "${arms[@]}"; do
      unset NPS_PYR_ALIAS NPS_PYR_VERIFY
      export NPS_PYR_TRACE=1
      if [[ $arm == alias ]]; then export NPS_PYR_ALIAS=1; fi
      taskset -c 4-7 ./alloc_probe "${size%x*}" "${size#*x}" > "micro/${size}_${rnd}_${arm}.csv"
    done
  done
done
for rnd in 1 2; do
  threads=(1 2 4)
  if [[ "$rnd" == 2 ]]; then threads=(4 2 1); fi
  for n in "${threads[@]}"; do
    unset NPS_PYR_ALIAS NPS_PYR_VERIFY
    NPS_PYR_TRACE=1 taskset -c 4-7 ./alloc_probe 1920 1080 "$n" > "micro/threads_${rnd}_${n}.csv"
  done
done
