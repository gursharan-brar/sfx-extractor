#!/usr/bin/env bash
# Set up captioncut: system tools (ffmpeg, tesseract) and the Python package.
# Safe to run more than once.
set -euo pipefail

cd "$(dirname "$0")/.."

need=()
for tool in ffmpeg ffprobe tesseract; do
  if ! which "$tool" >/dev/null 2>&1; then
    need+=("$tool")
  fi
done

if [ ${#need[@]} -gt 0 ]; then
  echo "missing: ${need[*]}"
  pkgs=()
  [[ " ${need[*]} " == *" ffmpeg "* || " ${need[*]} " == *" ffprobe "* ]] && pkgs+=(ffmpeg)
  [[ " ${need[*]} " == *" tesseract "* ]] && pkgs+=(tesseract-ocr tesseract-ocr-eng)
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "apt-get not available: install ${pkgs[*]} with your package manager (brew install ffmpeg tesseract)" >&2
    exit 1
  fi
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get install -y --no-install-recommends "${pkgs[@]}" \
    || { $SUDO apt-get update -qq && $SUDO apt-get install -y --no-install-recommends "${pkgs[@]}"; }
fi

# Fonts are only needed to build the test fixtures (ffmpeg drawtext).
if ! fc-list 2>/dev/null | grep -qi dejavu; then
  if command -v apt-get >/dev/null 2>&1; then
    SUDO=""; if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
    $SUDO apt-get install -y --no-install-recommends fonts-dejavu-core >/dev/null 2>&1 || true
  fi
fi

# In a cloud agent container (or any externally-managed system Python with no
# virtualenv active) pip needs --break-system-packages.
pip_flags=()
in_venv=$(python3 -c 'import sys; print(int(sys.prefix != sys.base_prefix))')
if [ -n "${CLAUDE_CODE_REMOTE:-}" ] || [ -f /.dockerenv ] || [ -n "${CODESPACES:-}" ] \
   || { [ "$in_venv" = "0" ] && ls /usr/lib/python3*/EXTERNALLY-MANAGED >/dev/null 2>&1; }; then
  pip_flags+=(--break-system-packages)
fi

python3 -m pip install -q ${pip_flags[@]+"${pip_flags[@]}"} -e ".[dev]"

echo
ffmpeg -version | head -1
tesseract --version 2>&1 | head -1
captioncut version
echo "ready: captioncut extract REEL.mp4 --pack NAME --creator @handle --prefix p1"
