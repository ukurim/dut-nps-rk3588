#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
phase=${1:?expected fixed or live}
rounds=(1)
instance=
case "$phase" in
    fixed) ;;
    live)
        rounds=(1 2)
        if [[ ${NPS_GMC_FTRACE:-1} == 1 ]]; then
            instance="/sys/kernel/tracing/instances/nps-gmc-latency-$$"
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
        fi
        ;;
    *) exit 2 ;;
esac
export NPS_P234_SCHEDULE=p34_on_r0 NPS_P234_MOTION_TRACE=1 NPS_PYR_BUILD_SERIAL=1 NPS_GMC_FIXED_STRIPES=1
export NPS_GMC_MOTION_LIB="$PWD/p234_ab/full_motion_latency.so"
arms=(baseline resize worker pinned combined)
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
            arm=${arms[(order+clip+round)%${#arms[@]}]}
            out="p234_ab/gmc_latency/$phase/${round}_${clip}_$arm"
            if [[ -f "$out/complete" ]]; then continue; fi
            mkdir -p "$out"
            mode=()
            case "$arm" in
                resize) mode=(NPS_LOCAL_SERIAL_RESIZE=1) ;;
                worker) mode=(NPS_RESIDUAL_WORKER=1) ;;
                pinned) mode=(NPS_RESIDUAL_WORKER=1 NPS_RESIDUAL_CPU=7) ;;
                combined) mode=(NPS_LOCAL_SERIAL_RESIZE=1 NPS_RESIDUAL_WORKER=1 NPS_RESIDUAL_CPU=7) ;;
            esac
            if [[ $phase == live ]]; then
                mode+=(NPS_GRAY_TRACE="$PWD/$out/gray.csv" NPS_PYR_BODY_STATS=1)
            fi
            echo "$out"
            if [[ -n $instance ]]; then
                : > "$instance/trace"
                echo 1 > "$instance/tracing_on"
            fi
            env -u NPS_LOCAL_SERIAL_RESIZE -u NPS_RESIDUAL_WORKER -u NPS_RESIDUAL_CPU -u NPS_GRAY_TRACE \
                LD_PRELOAD="$PWD/pyramid_ab/gmc_latency_probe.so" "${mode[@]}" ./env.sh p234_ab/gmc_replay.py \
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
