#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
exec python reality_view/diagnose_fusion.py
