#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD/results/reality/deps:$PWD/UVE/ml-depth-pro-2/src:$PWD"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
out=results/mid_v6
mkdir -p "$out"/{logs,data,weights,eval,diag,media,real}
job=${1:?choose diagnose, data, real, front, train, evaluate, audit, demo, benchmark, select, validate, metrics, media, check or report}
shift
case "$job" in
 diagnose|data|real|front|train|evaluate|audit|demo|benchmark|select|validate|metrics|media|check|report) ;;
 *) echo "Unknown job $job" >&2; exit 2 ;;
esac
if [[ ! -e $out/frozen.sha256 ]]; then
  sha256sum results/mid_v{4/weights/refine,5/weights/{motion,temporal}}.safetensors > "$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
if [[ "$job" == data && ( reality_view/v6_follow.cpp -nt "$out/follow.so" || reality_view/streets.cpp -nt "$out/follow.so" ) ]]; then
  g++ -std=c++17 -O3 -fPIC -shared reality_view/v6_follow.cpp -o "$out/follow.so"
fi
if [[ "$job" =~ ^(train|evaluate|demo|audit|benchmark|select|validate|check)$ && reality_view/v6_tracks.cpp -nt "$out/tracks.so" ]]; then
  g++ -std=c++17 -O3 -fPIC -shared reality_view/v6_tracks.cpp -o "$out/tracks.so"
  g++ -std=c++17 -O3 -fPIC -shared -DV6_TRAINING reality_view/v6_tracks.cpp -o "$out/tracks_train.so"
fi
if [[ "$job" =~ ^(train|evaluate|demo|audit|benchmark|select|validate|check)$ && reality_view/v6_finish.cu -nt "$out/finish.so" ]]; then
  nvcc -O3 -arch=sm_121 -Xcompiler -fPIC --shared reality_view/v6_finish.cu -o "$out/finish.so"
fi
exec python "reality_view/v6_${job}.py" "$@"
