#!/usr/bin/env bash
# Added for local RTX 2080 Ti inference on Linux.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 SERVER_PID" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
if [[ ! /proc/$1/exe -ef "$root/target/release/hdlab-serve" ]]; then
    echo "PID does not match this build of hdlab-serve" >&2
    exit 1
fi
kill -TERM "$1"
