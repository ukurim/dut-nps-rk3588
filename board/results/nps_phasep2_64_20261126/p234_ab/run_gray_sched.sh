#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
# An isolated instance keeps the system tracer settings untouched.
instance="/sys/kernel/tracing/instances/nps-gmc-gray-$$"
mkdir "$instance"
cleanup() {
    echo 0 > "$instance/tracing_on"
    rmdir "$instance"
}
trap cleanup EXIT
echo 0 > "$instance/tracing_on"
echo mono > "$instance/trace_clock"
echo 8192 > "$instance/buffer_size_kb"
for event in sched/sched_switch sched/sched_wakeup sched/sched_migrate_task irq/irq_handler_entry irq/irq_handler_exit; do
    echo 1 > "$instance/events/$event/enable"
done
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BUILD_SERIAL=1 NPS_PYR_BODY_STATS=1 NPS_GMC_FIXED_STRIPES=1
for round in 1 2; do
    for clip in 1 4 15; do
        frames=240
        if [[ $clip == 1 ]]; then frames=309; fi
        out="p234_ab/gray_sched/${round}_${clip}"
        if [[ -s "$out/scheduler.txt" && -s "$out/gmc_dispatch.json" ]]; then continue; fi
        mkdir -p "$out"
        echo "$out"
        : > "$instance/trace"
        echo 1 > "$instance/tracing_on"
        env LD_PRELOAD="$PWD/pyramid_ab/gmc_gray_probe.so" NPS_GRAY_TRACE="$PWD/$out/gray.csv" \
            ./env.sh p234_ab/gmc_replay.py \
            --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
            --out "$out" --frames "$frames" --phases live --cross --inflight 2 --masks 1,2 \
            > "$out/run.log" 2>&1 || { tail -25 "$out/run.log"; exit 1; }
        echo 0 > "$instance/tracing_on"
        cat "$instance/trace" > "$out/scheduler.txt"
    done
done
