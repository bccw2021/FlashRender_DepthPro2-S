#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
mkdir -p results/fusion_v13/{logs,weights,eval,media,pairs,latent}
job=${1:?choose pairs, train, distill, evaluate, render, templates, report or check}
shift
case "$job" in
 train|distill|evaluate|render|templates|report|check) ;;
 pairs) g++ -std=c++17 -O3 -fPIC -shared -DV13_DEPTH reality_view/streets.cpp -o results/fusion_v13/street.so; export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD" ;;
 *) echo 'Unrecognized job' >&2;exit 2 ;;
esac
exec python "reality_view/v13_${job}.py" "$@"
