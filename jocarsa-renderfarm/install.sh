#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if ! command -v ffmpeg >/dev/null; then
  echo 'Install FFmpeg first: sudo apt install ffmpeg' >&2
  exit 1
fi
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
printf '\nInstalled. Activate the environment: source .venv/bin/activate\n'
printf 'Then run: python render_queue.py worker\n'
printf 'In another terminal: python app.py\n'
