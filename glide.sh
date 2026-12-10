#!/usr/bin/env sh
# Glide launcher for macOS and Linux:   sh glide.sh
cd "$(dirname "$0")" || exit 1
echo
echo "  Glide - smooth out choppy AI video"
echo "  A free tool from AICreatorU - https://aicreatoru.com"
echo

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "  Glide needs Python 3.10 or newer: https://www.python.org/downloads/"
  echo "  (macOS with Homebrew: brew install python)"
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "  Glide needs FFmpeg."
  echo "  macOS:  brew install ffmpeg        (Homebrew: https://brew.sh)"
  echo "  Linux:  sudo apt install ffmpeg    (or your distro's package manager)"
  exit 1
fi
if ! "$PY" -c "import cv2, numpy" 2>/dev/null; then
  echo "  Installing Glide's Python packages. This only happens the first time..."
  "$PY" -m pip install -q -r requirements.txt \
    || "$PY" -m pip install -q --user -r requirements.txt \
    || "$PY" -m pip install -q --user --break-system-packages -r requirements.txt \
    || { echo "  Couldn't install the packages. See the README for a virtual-environment setup."; exit 1; }
fi
exec "$PY" -m glide "$@"
