#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../results/ablation"
encode() {
 local file=$1 name=$2
 local dest="previews/$name"
 mkdir -p "$dest"
 if [[ ! -s "$dest/081.webp" || "$file" -nt "$dest/001.webp" ]]; then
   ffmpeg -nostdin -loglevel error -y -i "$file" -vf scale=520:300 -threads 3 -quality 80 -c:v libwebp "$dest/%03d.webp"
 fi
}
encode ../comma2k19/city/input.mp4 input
for file in city/*.mp4; do
 [[ "$file" == *.partial.mp4 ]] && continue
 encode "$file" "$(basename "$file" .mp4)"
done
