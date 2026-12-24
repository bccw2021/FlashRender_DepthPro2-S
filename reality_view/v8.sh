#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
out=results/mid_v8
mkdir -p "$out"/{logs,weights,lidar,data,eval,media}
job=${1:?choose lidar, depth, sources, build, train, evaluate, replay, audit, media, check or report}
shift
case "$job" in
 lidar|depth|sources|build|train|evaluate|replay|audit|media|check|report) ;;
 *) echo "Unknown job $job" >&2;exit 2;;
esac
if [[ ! -f "$out/frozen.sha256" ]];then
 cat results/mid_v7/frozen.sha256 >"$out/frozen.sha256"
 sha256sum results/mid_v7/weights/joint.safetensors >>"$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
if [[ "$job" == media || "$job" == check || "$job" == build || "$job" == evaluate || "$job" == audit || "$job" == replay ]]; then
 if [[ reality_view/v8_memory.cpp -nt "$out/memory.so" ]];then
  g++ -O3 -fPIC -std=c++17 -shared reality_view/v8_memory.cpp -o "$out/memory.so"
 fi
fi
exec python "reality_view/v8_${job}.py" "$@"
