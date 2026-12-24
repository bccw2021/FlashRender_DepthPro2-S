#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
out=results/mid_v7
mkdir -p "$out"/{logs,weights,frames,pairs,media,eval}
job=${1:?choose index, frames, real, sim, train, evaluate, high, smoke, media, check or report}
shift
case "$job" in
 index|frames|real|sim|train|evaluate|high|smoke|media|check|report) ;;
 *) echo "Unknown job $job" >&2;exit 2;;
esac
if [[ ! -f "$out/frozen.sha256" ]];then
 sha256sum results/mid_v{4/weights/refine,5/weights/{motion,temporal},6/weights/{front,layer}}.safetensors >"$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
if [[ reality_view/v7_project.cpp -nt "$out/project.so" ]];then
  g++ -O3 -fPIC -std=c++17 -shared reality_view/v7_project.cpp -o "$out/project.so"
fi
if [[ "$job" == sim ]];then python reality_view/v7_build.py;fi
exec python "reality_view/v7_${job}.py" "$@"
