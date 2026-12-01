#!/bin/bash
# One-time setup for the local clip pipeline on an Apple Silicon Mac.
# Run from the project root:   cd ~/Projects/clipper-agent && ./setup.sh
set -uo pipefail
cd "$(dirname "$0")"; HERE="$(pwd)"
say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail=0

[ "$(uname -s)" = "Darwin" ] || echo "warning: this script is written for macOS"
if ! command -v brew >/dev/null 2>&1; then
  [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)" || { echo "Homebrew not found. Install it from https://brew.sh first."; exit 1; }
fi

say "Installing ffmpeg-full (has libass for captions), yt-dlp, deno (YouTube JS for yt-dlp), python@3.12"
# Homebrew's plain 'ffmpeg' formula no longer includes libass; ffmpeg-full does (keg-only, so it won't clash).
brew install ffmpeg-full yt-dlp deno python@3.12 || fail=1
brew upgrade yt-dlp >/dev/null 2>&1 || true
FF=/opt/homebrew/opt/ffmpeg-full/bin
export PATH="$FF:/opt/homebrew/bin:$PATH"

say "Installing the Anton font"
if ! ls ~/Library/Fonts/Anton-Regular.ttf /Library/Fonts/Anton-Regular.ttf >/dev/null 2>&1; then
  brew install --cask font-anton || curl -fsSL -o ~/Library/Fonts/Anton-Regular.ttf \
    https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf || fail=1
fi

say "Creating Python venv with dependencies from requirements.txt"
PY=/opt/homebrew/opt/python@3.12/bin/python3.12
[ -x "$PY" ] || PY=python3
[ -d venv ] || "$PY" -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q -r requirements.txt || fail=1
# optional CPU fallback if mlx-whisper ever breaks (comment out to save ~200MB)
venv/bin/pip install -q faster-whisper || echo "(faster-whisper fallback not installed; mlx-whisper will be used)"

say "Pre-downloading the Whisper model (mlx-community/whisper-medium.en-mlx)"
venv/bin/python - <<'PYEOF' || echo "warning: model pre-download failed; it will download on first run"
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/whisper-medium.en-mlx")
print("whisper model ready")
PYEOF

say "Face detector model (YuNet)"
mkdir -p models state logs work
if [ ! -s models/face_detection_yunet_2023mar.onnx ]; then
  curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx || fail=1
fi
[ -f state/used_videos.txt ] || printf '# "<video id> <creator key> <date>"\n' > state/used_videos.txt
chmod +x bin/*.py bin/*.sh examples/*.sh 2>/dev/null

say "Output folder"
OUT=$(venv/bin/python -c "import json,os;print(os.path.expanduser(json.load(open('config.json'))['output_root']))")
mkdir -p "$OUT" && echo "clips will be saved under: $OUT/<date>/"

say "Environment check (ffmpeg libass, fonts, YuNet, llama-swap + swift-1.5-qwen3.8-27b)"
venv/bin/python bin/run_daily.py check || {
  echo
  echo "Something above is MISSING. Common fixes:"
  echo " - llama-swap: curl -s http://127.0.0.1:8080/v1/models should list swift-1.5-qwen3.8-27b."
  echo " - If not, start your llama-swap server. First request may wait while Swift loads. Don't load other big models at the same time."
  fail=1; }

[ $fail = 0 ] && say "Setup complete. Next: see README.md, step 2 (render test)." || say "Setup finished with problems (see above)."
exit $fail
