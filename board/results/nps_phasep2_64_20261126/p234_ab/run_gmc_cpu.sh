#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
suite=${1:?expected affinity, threads, stack, or confirm}
phase=${2:?expected fixed or live}
rounds=(1 2)
probe=pyramid_ab/gmc_latency_probe.so
case "$suite" in
    affinity) arms=(default uavswarm) ;;
    threads) arms=(cv4 cv2 cv1) ;;
    confirm) arms=(cv4 cv3 cv2) ;;
    stack) arms=(stack); probe=pyramid_ab/gmc_stack_probe.so ;;
    *) exit 2 ;;
esac
instance=
case "$phase" in
    fixed) rounds=(1) ;;
    live)
        if [[ $suite == affinity || $suite == threads ]]; then
            instance="/sys/kernel/tracing/instances/nps-gmc-cpu-$$"
            mkdir "$instance"
            cleanup() {
                echo 0 > "$instance/tracing_on"
                rmdir "$instance"
            }
            trap cleanup EXIT
            echo 0 > "$instance/tracing_on"
            echo mono > "$instance/trace_clock"
            echo 16384 > "$instance/buffer_size_kb"
            for event in sched/sched_switch sched/sched_wakeup sched/sched_migrate_task irq/irq_handler_entry irq/irq_handler_exit; do
                echo 1 > "$instance/events/$event/enable"
            done
        fi
        ;;
    *) exit 2 ;;
esac
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BUILD_SERIAL=1 NPS_GMC_FIXED_STRIPES=1
export NPS_GMC_MOTION_LIB="$PWD/p234_ab/full_motion_latency.so"
for round in "${rounds[@]}"; do
    for clip in 1 4 15; do
        frames=120
        if [[ $phase == live ]]; then
            frames=240
            if [[ $clip == 1 ]]; then frames=309; fi
        fi
        for ((i=0; i<${#arms[@]}; i++)); do
            order=$i
            if ((round % 2 == 0)); then order=$((${#arms[@]}-1-i)); fi
            arm=${arms[(order+clip)%${#arms[@]}]}
            out="p234_ab/gmc_cpu/$suite/$phase/${round}_${clip}_$arm"
            if [[ -f "$out/complete" ]]; then continue; fi
            mkdir -p "$out"
            mode=()
            case "$arm" in
                uavswarm) mode=(NPS_CPU_AFFINITY=uavswarm) ;;
                cv1|cv2|cv3|cv4) mode=(NPS_OPENCV_THREADS="${arm#cv}") ;;
                stack) mode=(NPS_GMC_STACK="$PWD/$out/stacks.csv") ;;
            esac
            if [[ $phase == live && $suite != confirm ]]; then
                mode+=(NPS_GRAY_TRACE="$PWD/$out/gray.csv" NPS_PYR_BODY_STATS=1)
            fi
            echo "$out"
            if [[ -n $instance ]]; then
                : > "$instance/trace"
                echo 1 > "$instance/tracing_on"
            fi
            env -u NPS_CPU_AFFINITY -u NPS_OPENCV_THREADS -u NPS_GMC_STACK -u NPS_LOCAL_SERIAL_RESIZE \
                -u NPS_RESIDUAL_WORKER -u NPS_RESIDUAL_CPU -u NPS_GRAY_TRACE \
                LD_PRELOAD="$PWD/$probe" "${mode[@]}" ./env.sh p234_ab/gmc_replay.py \
                --input "../nps_single_r0_20261126/mpp_main_h264/media/Clip_$clip.mp4" \
                --out "$out" --frames "$frames" --phases "$phase" --cross --inflight 2 --masks 1,2 \
                > "$out/run.log" 2>&1 || { tail -35 "$out/run.log"; exit 1; }
            if [[ -n $instance ]]; then
                echo 0 > "$instance/tracing_on"
                cat "$instance/trace" > "$out/scheduler.txt"
            fi
            touch "$out/complete"
        done
    done
done
