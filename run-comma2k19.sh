#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export TORCH_HOME="$PWD/models/torch" HF_HOME="$PWD/models/hf" HF_HUB_OFFLINE=1
export IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)" OMP_NUM_THREADS=4
export FLASHRENDER_RELEASE_CACHE=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
dataset="${COMMA_ROOT:-$HOME/.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d/raw_data}"
base=results/comma2k19
mkdir -p "$base/clips"
run_test() {
    local name=$1 source_path=$2
    local output="$base/$name" clip="$base/clips/$name.mp4"
    local generated="$output/onpolicy_epoch5_4NFE_cam1.mp4"
    mkdir -p "$output"
    printf '%s\n' "$dataset/$source_path/video.hevc" > "$output/source.txt"
    ffmpeg -nostdin -loglevel error -y -r 20 -i "$dataset/$source_path/video.hevc" -frames:v 81 -c:v libx264 -threads 4 -crf 0 -preset fast "$clip" || return 1
    python inference.py blip_path=models/blip eval.video_path="$clip" eval.output_dir="$base" \
        eval.ckpt_path=models/checkpoints/onpolicy_epoch_5.safetensors \
        eval.num_inference_steps=4 eval.inference_mode=any eval.cam_type=1 >"$output/inference.log" 2>&1 || return 1
    ffmpeg -nostdin -loglevel error -y -i "$output/input.mp4" -i "$generated" -filter_complex hstack=inputs=2 \
        -threads 4 -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p -movflags +faststart "$output/comparison.mp4" || return 1
    python evaluate.py --pose-only --data_path "$generated" >"$output/eval.log" 2>&1 || return 1
    cat "$output/onpolicy_epoch5_4NFE_cam1.pose.txt"
}
if [[ $# -gt 1 || ! ${1:-highway} =~ ^(highway|city|night)$ ]]; then
    echo "Usage: $0 [highway|city|night]" >&2
    exit 2
fi
failed=0
while read -r name path; do
    if [[ $# -gt 0 && "$1" != "$name" ]]; then continue; fi
    echo "$(date -Is) $name"
    run_test "$name" "$path" </dev/null || { echo "$name failed, see $base/$name"; failed=1; }
done <<'CASES'
highway Chunk_10/99c94dc769b5d96e|2018-11-16--10-00-42/32
city Chunk_5/99c94dc769b5d96e|2018-07-06--12-32-39/28
night Chunk_2/b0c9d2329ad1606b|2018-10-05--20-46-40/8
CASES
if ((failed)); then exit 1; fi
cases=(highway city night)
if [[ $# -eq 1 ]]; then cases=("$1"); fi
python - "${cases[@]}" <<'PYTHON'
import cv2, sys, numpy as np, json
from pathlib import Path
root = Path("results/comma2k19")
model = "onpolicy_epoch5_4NFE_cam1"
def check(path,w,h):
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FPS)==20, path
    n=0
    while True:
        ok,frame=video.read()
        if not ok: break
        assert frame.shape==(h,w,3) and frame.std()>1,(path,n)
        n+=1
    video.release()
    assert n==81,(path,n)
for name in sys.argv[1:]:
    folder = root / name
    check(root/'clips'/f'{name}.mp4',1164,874)
    for tag in ['input',model]:
        check(folder/f'{tag}.mp4',832,480)
        for key,shape in [('pose',(81,4,4)),('intrinsics',(81,4))]:
            a=np.load(folder/tag/key/f'{tag}.npz')['data']
            if key=='pose': a_pose=a
            assert a.shape==shape and np.isfinite(a).all(), (name,tag,key)
    check(folder/'comparison.mp4',1664,480)
    metrics = {k:float(v) for k,v in (l.split(': ') for l in (folder/f'{model}.pose.txt').read_text().splitlines())}
    assert np.isfinite(metrics['RotErr'])
    r = a_pose[0,:3,:3].T @ a_pose[-1,:3,:3]
    yaw = float(np.degrees(np.arctan2(r[0,2], r[2,2])))
    report = dict(yaw_degrees=round(yaw,2),name=name,source=(folder/'source.txt').read_text().strip(),frames=81,fps=20,rotation_error_degrees=metrics['RotErr'])
    print(report)
    (folder/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
PYTHON
if [[ $# -eq 0 ]]; then
    cd "$base"
    printf "file '%s/comparison.mp4'\n" "${cases[@]}" > playlist.txt
    ffmpeg -nostdin -loglevel error -y -f concat -safe 1 -i playlist.txt -c copy -movflags +faststart comparison.mp4
fi
