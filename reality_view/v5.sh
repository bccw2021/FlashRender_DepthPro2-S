#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
mkdir -p results/mid_v5/{real,weights,media,eval,logs,extra}
job=${1:?choose real, motion, extra, train, evaluate, audit, benchmark, demo, metrics, media, check, recheck or report}
shift
if [[ "$job" =~ ^(train|evaluate|demo|benchmark|audit|recheck)$ ]]; then
  if [[ reality_view/v5_memory.cu -nt results/mid_v5/memory.so || reality_view/v4_geometry.cu -nt results/mid_v5/memory.so ]]; then
    nvcc -O3 -arch=sm_121 -Xcompiler -fPIC --shared reality_view/v5_memory.cu -o results/mid_v5/memory.so
  fi
  if [[ reality_view/v5_tracks.cpp -nt results/mid_v5/tracks.so ]]; then
    g++ -O3 -std=c++17 -fPIC -shared reality_view/v5_tracks.cpp -o results/mid_v5/tracks.so
  fi
  # Temporal weights were fitted before the near-field filter was introduced.
  if [[ "$job" =~ ^(train|recheck)$ && reality_view/v5_tracks.cpp -nt results/mid_v5/tracks_train.so ]]; then
    g++ -O3 -std=c++17 -fPIC -shared -DV5_TRAINING reality_view/v5_tracks.cpp -o results/mid_v5/tracks_train.so
  fi
fi
case "$job" in
 real|extra|demo|benchmark) export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD" ;;
 motion|train|evaluate|audit|metrics|media|check|recheck|report) ;;
 *) echo "Unknown job $job" >&2;exit 2 ;;
esac
exec python "reality_view/v5_${job}.py" "$@"
