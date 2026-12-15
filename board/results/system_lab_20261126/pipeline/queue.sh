#!/bin/bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
cc -O2 -Wall -shared -fPIC "$here/queue_probe.c" -o "$here/queue_probe.so" $(pkg-config --cflags --libs gstreamer-app-1.0) -ldl
export LD_PRELOAD="$here/queue_probe.so"
exec bash "$here/run.sh" --suite queue "$@"
