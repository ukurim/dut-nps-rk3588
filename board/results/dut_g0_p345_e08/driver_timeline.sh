#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?new output directory}
mkdir "$out"
rate=${2:-30}
shift 2
video="$out/video.mp4"
python3 "$here/pressure_media.py" "$here/decode_probe/video03_h264.mp4" "$video" "$rate"
trace=/sys/kernel/tracing
[[ -d "$trace/instances" ]] || trace=/sys/kernel/debug/tracing
instance="$trace/instances/dut_$$"
mkdir "$instance"
cleanup() {
  echo 0 > "$instance/tracing_on"
  echo 0 > "$instance/events/irq/irq_handler_entry/enable"
  rmdir "$instance"
}
trap cleanup EXIT
grep npu /proc/interrupts > "$out/interrupts.txt"
mapfile -t irqs < <(sed -n 's/^ *\([0-9][0-9]*\):.*fdab0000\.npu.*/\1/p' "$out/interrupts.txt")
[[ ${#irqs[@]} == 3 ]]
echo 0 > "$instance/tracing_on"
echo mono > "$instance/trace_clock"
echo 256 > "$instance/buffer_size_kb"
printf 'irq == %s || irq == %s || irq == %s\n' "${irqs[@]}" > "$instance/events/irq/irq_handler_entry/filter"
echo 1 > "$instance/events/irq/irq_handler_entry/enable"
echo 1 > "$instance/tracing_on"
LD_PRELOAD="$here/dut_submit_trace.so" "$here/env.sh" "$here/replay_dut.py" --video "$video" --out "$out/replay.json" \
  --split --mask 2 --frames 100 --samples 1 --optimize rgb gate output dfl --cross "$@" 2> "$out/submits.log"
echo 0 > "$instance/tracing_on"
cat "$instance/trace" > "$out/irq.trace"
for p in "$instance"/per_cpu/cpu*/stats; do cat "$p"; done > "$out/trace_stats.txt"
