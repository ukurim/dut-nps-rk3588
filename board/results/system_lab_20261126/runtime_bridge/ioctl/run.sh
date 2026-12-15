#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
here=$PWD
out=${1:?fresh output directory}
candidate=${2:?native_fd or nchw}
mkdir "$out"
out=$(realpath "$out")
strace -f -ttt -T -yy -s 160 -X verbose -e trace=ioctl,write -o "$out/syscalls.log" \
    env LD_PRELOAD="$here/../../front_focus/cache/ioctl_args.so" bash ../impl/env.sh "$here/probe.py" "$out" "$candidate" \
    2>"$out/scope.log"
python3 "$here/summarize.py" "$out"
