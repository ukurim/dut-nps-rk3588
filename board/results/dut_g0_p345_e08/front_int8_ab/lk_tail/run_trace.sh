#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dut=$(realpath "$here/../..")
video=$(realpath "${1:?source H.264}")
result=$(realpath -m "${2:?new output directory}")
frames=${3:?frame count}
shift 3
if (( $# == 0 )); then set -- plain_a sched_a bodies_a bodies_b sched_b plain_b; fi
mkdir -p "$result"

instance="/sys/kernel/tracing/instances/dut-lk-$$"
mkdir "$instance"
cleanup() {
    echo 0 > "$instance/tracing_on"
    rmdir "$instance"
}
trap cleanup EXIT
echo 0 > "$instance/tracing_on"
echo mono > "$instance/trace_clock"
echo 16384 > "$instance/buffer_size_kb"
echo f0 > "$instance/tracing_cpumask"
for event in sched_switch sched_wakeup sched_wakeup_new sched_migrate_task; do
    echo 1 > "$instance/events/sched/$event/enable"
done
if [[ -f "$instance/events/power/cpu_frequency/enable" ]]; then
    echo 1 > "$instance/events/power/cpu_frequency/enable"
fi
cat "$instance/trace_clock" > "$result/trace_clock.txt"

for trial in "$@"; do
    out="$result/$trial"
    mkdir "$out"
    additions=()
    profile=()
    case "$trial" in
        plain_*) ;;
        sched_*) profile=(--motion-profile) ;;
        bodies_*)
            profile=(--motion-profile)
            additions=(
                "LD_PRELOAD=$dut/../nps_phasep2_64_20261126/pyramid_ab/gmc_latency_probe.so"
                "NPS_PYR_SPANS=$out/pyramid.csv" NPS_PYR_SPANS_ALL=1 NPS_PYR_BODY_STATS=1
                "NPS_MOTION_PAR_SPANS=$out/parallel.csv" "NPS_GRAY_TRACE=$out/gray.csv"
            ) ;;
        flow_*|stacks_*)
            profile=(--motion-profile)
            additions=("LD_PRELOAD=$here/flow_probe.so" NPS_PYR_BODY_STATS=1
                       "NPS_MOTION_PAR_SPANS=$out/parallel.csv" "NPS_PYR_SPANS=$out/pyramid.csv")
            if [[ "$trial" == stacks_* ]]; then
                additions+=("DUT_LK_STACK_FILE=$out/stacks.csv" "DUT_LK_MAPS_FILE=$out/maps.txt")
            fi ;;
        *) exit 2 ;;
    esac
    if [[ "$trial" == *_worker ]]; then
        profile+=(--motion-library "$here/full_motion_worker.so" --residual-worker)
    fi
    printf 'DUT %s\n' "$trial"
    if (( ${#profile[@]} )); then
        : > "$instance/trace"
        echo 1 > "$instance/tracing_on"
    fi
    precision=int8
    if [[ "$trial" == *_fp16 ]]; then precision=fp16; fi
    env -u NPS_OPENCV_THREADS -u NPS_CPU_AFFINITY -u NPS_RESIDUAL_WORKER -u NPS_RESIDUAL_CPU \
        -u NPS_PYR_BASE_SERIAL -u NPS_PYR_BUILD_SERIAL -u NPS_GMC_FIXED_STRIPES \
        -u NPS_LOCAL_SERIAL_RESIZE "${additions[@]}" \
        "$dut/env.sh" "$dut/front_int8_ab/replay_front_ab.py" "$precision" "$video" "$out/replay.json" \
        --frames "$frames" --samples 4 "${profile[@]}" > "$out/replay.log" 2>&1 || {
            tail -40 "$out/replay.log"
            exit 1
        }
    if (( ${#profile[@]} )); then
        echo 0 > "$instance/tracing_on"
        cat "$instance/trace" | gzip -1 > "$out/scheduler.txt.gz"
    fi
    cat "$out/replay.log"
done
