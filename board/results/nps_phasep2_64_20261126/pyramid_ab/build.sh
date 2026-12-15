#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python3 build.py
g++ -O3 -std=c++17 -pthread alloc_probe.cpp -o alloc_probe $(pkg-config --cflags --libs opencv4)
g++ -O3 -std=c++17 -fPIC -shared stages.cpp -o stages.so -Wl,--no-as-needed $(pkg-config --cflags opencv4) -lopencv_video -lopencv_imgproc -lopencv_core -ldl
