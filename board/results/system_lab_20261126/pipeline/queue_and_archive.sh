#!/bin/bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
bash "$here/queue.sh" "$@"
bash "$here/run.sh" --suite archive39 "$@"
bash "$here/run.sh" --suite depthcheck "$@"
