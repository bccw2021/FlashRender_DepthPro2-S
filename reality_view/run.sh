#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
task="${1:?Usage: run.sh setup|depth|project|mesh|render|compare}"
shift
case "$task" in
 setup)
    uv pip install --python .venv/bin/python --target results/reality/deps --no-deps timm==1.0.30 pillow-heif==1.1.1 huggingface-hub==1.21.0
    uv pip install --python .venv/bin/python --target results/reality/deps httpx==0.28.1
    ;;
 depth)
    export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
    python reality_view/depth.py "$@" ;;
 render) python reality_view/retake.py "$@" ;;
 mesh) g++ -std=c++17 -O3 -shared -fPIC reality_view/raster.cpp -o results/reality/raster.so; python reality_view/mesh.py "$@" ;;
 project) python reality_view/project.py "$@" ;;
 compare) python reality_view/compare.py "$@" ;;
 *) echo "Unknown action $task" >&2; exit 2 ;;
esac
