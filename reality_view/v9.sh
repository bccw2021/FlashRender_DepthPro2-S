#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
out=results/mid_v9
mkdir -p "$out"/{logs,weights,labels,data,eval,media}
job=${1:?choose labels, boxes, detection, build, train, evaluate, replay, sustained, overlap, identity, check, media or report}
shift
case "$job" in
 labels|boxes|detection|build|train|evaluate|replay|sustained|overlap|identity|check|media|report) ;;
 *) echo "Unknown job $job" >&2;exit 2;;
esac
if [[ ! -f "$out/frozen.sha256" ]];then
 cat results/mid_v8/frozen.sha256 >"$out/frozen.sha256"
 sha256sum results/mid_v8/weights/{align,temporal}.safetensors >>"$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
if [[ "$job" =~ ^(build|replay|sustained|overlap)$ && reality_view/v9_memory.cu -nt "$out/memory.so" ]];then
 nvcc -O3 -arch=sm_121 -Xcompiler -fPIC --shared reality_view/v9_memory.cu -o "$out/memory.so"
fi
exec python "reality_view/v9_${job}.py" "$@"
