#!/bin/sh
set -eu
cd "$(dirname "$0")"
cxx=${CXX:-g++}
eigen=${EIGEN_INCLUDE:-/usr/include/eigen3}
library=${1:-libmot640.so}
"$cxx" -O2 -ffp-contract=off -DNDEBUG -std=c++17 -fPIC -shared -I"$eigen" \
    mot640.cpp tracker.cpp geometry.cpp identity.cpp lap.cpp -o "$library"
if [ "$(basename "$library")" = libmot640.so ]; then
    out=$(dirname "$library")
    "$cxx" -O2 -std=c++17 check640.cpp -L"$out" -Wl,-rpath,'$ORIGIN' -lmot640 -o "$out/check640"
fi
