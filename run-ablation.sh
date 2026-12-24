#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" HF_HUB_OFFLINE=1
export FLASHRENDER_RELEASE_CACHE=1 TOKENIZERS_PARALLELISM=false
export IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
if [[ ${1:-} == --evaluate ]]; then
    shift
    python ablation_metrics.py "$@"
else
    python ablate.py "$@"
fi
