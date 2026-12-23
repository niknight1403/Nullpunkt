#!/usr/bin/env bash
# Real CPU render with no API, CUDA or model dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${1:-outputs/cosmos.mp4}"
[[ ! -e "$dest" ]] || { echo "Output exists: $dest" >&2; exit 1; }
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$(dirname "$dest")/cosmos.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp render/cosmos.cpp -o "$tmp/render"
"$tmp/render" | ffmpeg -nostdin -loglevel error -xerror -f rawvideo -pix_fmt rgb24 \
  -s 1920x804 -r 24 -i - -c:v libx264 -threads 3 -preset fast -crf 15 -pix_fmt yuv420p \
  -movflags +faststart "$tmp/clip.mp4"
python3 - "$tmp/clip.mp4" <<'PY'
import sys
from render.trailer import check_video, run
check_video(sys.argv[1], 240)
run('-i', sys.argv[1], '-f', 'null', '-')
PY
mv "$tmp/clip.mp4" "$dest"
echo "$dest"
