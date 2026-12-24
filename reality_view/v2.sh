#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
mkdir -p results/mid_v2/{pairs,logs,previews,priors,runs,media} results/reality
job=${1:?choose data, clips, templates, priors, train, infer, report, or check}
shift
if [[ "$job" == data ]]; then
  g++ -std=c++17 -O3 -fPIC -shared reality_view/avenue.cpp -o results/mid_v2/avenue.so
  g++ -std=c++17 -O3 -fPIC -shared reality_view/raster.cpp -o results/reality/raster.so
fi
case "$job" in
 data|clips|train) export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD" ;;
 templates|priors|infer|report|check) ;;
 *) echo "Unknown job $job" >&2; exit 2 ;;
esac
exec python "reality_view/v2_${job}.py" "$@"
