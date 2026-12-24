#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
mkdir -p results/mid_v4/{logs,labels,weights,eval,media}
job=${1:?choose labels, motion, train, refine, evaluate, fresh, raster, benchmark, demo, metrics, media, check or report}
shift
if [[ "$job" == refine ]]; then export V4_REFINE=1; job=train; fi
if [[ "$job" =~ ^(train|evaluate|demo|benchmark|fresh)$ ]] && [[ reality_view/v4_geometry.cu -nt results/mid_v4/geometry.so ]]; then
  nvcc -O3 -arch=sm_121 -Xcompiler -fPIC --shared reality_view/v4_geometry.cu -o results/mid_v4/geometry.so
fi
if [[ "$job" == train ]]; then export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"; fi
case "$job" in
  labels) g++ -std=c++17 -O3 -fPIC -shared -DV4_LABELS reality_view/avenue.cpp -o results/mid_v4/labels.so ;;
  benchmark|demo|raster|fresh) export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
    if [[ reality_view/raster.cpp -nt results/mid_v4/raster.so ]]; then
      g++ -O3 -std=c++17 -fopenmp -DV4_PARALLEL -fPIC -shared reality_view/raster.cpp -o results/mid_v4/raster.so
    fi
    if [[ ! -f results/reality/raster.so ]]; then
      mkdir -p results/reality
      g++ -std=c++17 -O3 -fPIC -shared reality_view/raster.cpp -o results/reality/raster.so
    fi ;;
  motion|train|evaluate|metrics|media|check|report) ;;
  *) echo "Unknown job $job" >&2; exit 2 ;;
esac
exec python "reality_view/v4_${job}.py" "$@"
