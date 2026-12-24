#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
mkdir -p results/mid results/reality
action=${1:?choose pairs, cache, train, evaluate, templates, full-features, full-render, report or verify}
shift
case "$action" in
 pairs)
    g++ -std=c++17 -O3 -fPIC -shared reality_view/streets.cpp -o results/mid/streets.so
    g++ -std=c++17 -O3 -fPIC -shared reality_view/raster.cpp -o results/reality/raster.so
    export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
    python reality_view/mid_data.py "$@" ;;
 cache) python reality_view/mid_cache.py "$@" ;;
 train|evaluate) python reality_view/mid_train.py "$action" "$@" ;;
 full-features) PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD" python reality_view/mid_full.py extract "$@" ;;
 full-render) python reality_view/mid_full.py render "$@" ;;
 templates) python reality_view/mid_reference.py "$@" ;;
 report) python reality_view/mid_report.py "$@" ;;
 verify) python reality_view/mid_verify.py "$@" ;;
 *) exit 2 ;;
esac
