#!/usr/bin/env bash
# Added for local RTX 2080 Ti inference on Linux.
set -euo pipefail
if [[ $# != 2 || ( $1 != t3 && $1 != t2 ) ]]; then
    echo "Usage: $0 t3|t2 CHECKPOINT_DIR" >&2
    exit 2
fi
: "${HDLAB_API_KEY:?Export HDLAB_API_KEY before starting}"
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
port=${HDLAB_PORT:-8080}
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Invalid HDLAB_PORT" >&2
    exit 2
fi
for file in model.fitq tokenizer.json config.json; do
    [[ -s "$2/$file" ]] || { echo "Missing $2/$file" >&2; exit 1; }
done
export LD_LIBRARY_PATH="$root/build/sm75/cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HDLAB_GLIMMER_GRAPH=1
unset HDLAB_GLIMMER_HOST_EMBED HDLAB_GLIMMER_KV_BF16
exec "$root/target/release/hdlab-serve" --profile "$root/configs/2080ti-$1.toml" \
    --checkpoint "$2" --model muse-glimmer-1.5 --listen "127.0.0.1:$port"
