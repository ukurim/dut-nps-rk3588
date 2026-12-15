#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x ./check640 ]; then chmod +x ./check640; fi
exec ./check640 fixtures/*.bin
