#!/bin/bash
# Downloads the 5 source sections used by examples/clips.json (Kai Cenat GTA 6 stream, 2026-11-19)
# so you can run: bin/run_daily.py render_example examples/clips.json
# Uses the same direct-URL + ffmpeg method as the pipeline. Takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p sections
export PATH="/opt/homebrew/opt/ffmpeg-full/bin:/opt/homebrew/bin:$PATH"
URL="https://www.youtube.com/watch?v=VZqAPdUvqnQ"
COOKIES=()
[ -n "${BROWSER_COOKIES:-}" ] && COOKIES=(--cookies-from-browser "$BROWSER_COOKIES")
mapfile_urls() { yt-dlp ${COOKIES[@]+"${COOKIES[@]}"} --no-warnings -f 'bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba' -g "$URL"; }
URLS=$(mapfile_urls); V=$(echo "$URLS" | sed -n 1p); A=$(echo "$URLS" | sed -n 2p)
for spec in 410:110 7935:75 25070:180 23570:60 7000:100; do
  s=${spec%%:*}; d=${spec##*:}
  [ -f "sections/sec_$s.mkv" ] && { echo "have sec_$s.mkv"; continue; }
  echo "grabbing sec_$s.mkv ($d s)"
  ffmpeg -v error -y -ss "$s" -i "$V" -ss "$s" -i "$A" -t "$d" -map 0:v:0 -map 1:a:0 \
    -c:v libx264 -crf 15 -preset veryfast -c:a pcm_s16le -ar 48000 "sections/sec_$s.mkv"
done
echo "done. Now: ~/Projects/clipper-agent/venv/bin/python ~/Projects/clipper-agent/bin/run_daily.py render_example ~/Projects/clipper-agent/examples/clips.json"
