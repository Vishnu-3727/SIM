#!/usr/bin/env bash
# Combine episode camera MP4s into side-by-side preview videos.
# Usage: tools/episode_preview.sh <run_dir_or_episode_dir> [out_dir]
# Requires ffmpeg on PATH; writes <env>_<episode>_preview.mp4 to out_dir (default ./previews).

set -euo pipefail
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: $0 <run_dir_or_episode_dir> [out_dir]" >&2; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "install it: sudo apt install ffmpeg" >&2; exit 1; }

src_dir=$1
out_dir=${2:-./previews}   # recordings are written by the (root) simulator container, so not next to them
mkdir -p "$out_dir"
count=0

while IFS= read -r -d '' fp; do
    ep_dir=$(dirname "$fp")
    ep_name=$(basename "$ep_dir")
    env_name=$(basename "$(dirname "$ep_dir")")
    lh="$ep_dir/left_hand_camera_rgb.mp4"
    rh="$ep_dir/right_hand_camera_rgb.mp4"
    out="$out_dir/${env_name}_${ep_name}_preview.mp4"

    if [[ -f "$lh" && -f "$rh" ]]; then
        ffmpeg -nostdin -loglevel error -i "$fp" -i "$lh" -i "$rh" -filter_complex "[0:v]scale=-2:360[a];[1:v]scale=180:180[b];[2:v]scale=180:180[c];[b][c]vstack[d];[a][d]hstack" -shortest -c:v libx264 -crf 28 -preset veryfast -pix_fmt yuv420p -an -y "$out"
    else
        ffmpeg -nostdin -loglevel error -i "$fp" -vf "scale=-2:360" -c:v libx264 -crf 28 -preset veryfast -pix_fmt yuv420p -an -y "$out"
    fi

    status="unknown"
    if [[ -f "$ep_dir/manifest.json" ]]; then
        status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status","unknown"))' "$ep_dir/manifest.json" 2>/dev/null || echo "unknown")
    fi
    size=$(du -h "$out" | cut -f1)
    printf '%s (%s) status=%s\n' "$out" "$size" "$status"
    count=$((count + 1))
done < <(find "$src_dir" -name first_person_camera_rgb.mp4 -print0 | sort -z)

if [[ "$count" -eq 0 ]]; then
    echo "no episode videos found under $src_dir" >&2
    exit 1
fi
