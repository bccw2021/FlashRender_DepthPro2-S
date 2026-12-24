#!/usr/bin/env bash
# Same native FlashRender input for both conditions. DepthPro2 uses a separate HF environment.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
if [[ ${1:-} == features ]]; then
    export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
fi
exec python reality_view/original_depth.py "$@"
