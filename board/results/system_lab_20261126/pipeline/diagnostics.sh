#!/bin/bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
for suite in screen api memory; do
    bash "$here/run.sh" --suite "$suite" "$@"
done
