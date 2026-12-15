#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=armv8.2-a+fp16 -ffp-contract=off -Wall -Wextra -Werror \
  -shared -fPIC dut_kernels.cpp ../nps_phasep2_64_20261126/gate_ab/pack.cpp -o dut_kernels.so
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC dut_post.cpp \
  $(pkg-config --cflags --libs opencv4) -o dut_post.so
root=$(realpath ../../..)
sdk=$(rg --files "$root/board/results/yolo960_split_int8_Y1xCMV" -g rknn_api.h)
g++ -std=c++17 -O3 -march=armv8.2-a+fp16 -ffp-contract=off -Wall -Wextra -Werror \
  dut_native.cpp -I"$(dirname "$sdk")" -L"$root/board/vendor_runtime" -lrknnrt \
  -L. -l:dut_kernels.so -l:dut_post.so -Wl,-rpath,'$ORIGIN' $(pkg-config --cflags --libs opencv4 openssl) \
  -ldl -pthread -o dut_native
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -shared unpaced.cpp \
  $(pkg-config --cflags --libs gstreamer-1.0) -ldl -o dut_unpaced.so
gcc -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -shared -fPIC submit_trace.c submit_trace.S -o dut_submit_trace.so
