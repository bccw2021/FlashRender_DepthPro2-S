#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
mkdir -p results/mid_v3/{logs,cross,priors,student,media,eval}
job=${1:?choose data, teacher, train, evaluate, metrics, media, benchmark, demo, report, or check}
shift
case "$job" in
  data) g++ -std=c++17 -O3 -fPIC -shared reality_view/crossing.cpp -o results/mid_v3/crossing.so ;;
  benchmark|demo)
    if [[ ! -f results/reality/raster.so ]]; then
      mkdir -p results/reality
      g++ -std=c++17 -O3 -fPIC -shared reality_view/raster.cpp -o results/reality/raster.so
    fi ;;
  teacher|train|evaluate|metrics|media|report|check) ;;
  *) echo "unknown job $job" >&2; exit 2 ;;
esac
case "$job" in
  data|benchmark|demo) export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD" ;;
esac
exec python "reality_view/v3_${job}.py" "$@"
