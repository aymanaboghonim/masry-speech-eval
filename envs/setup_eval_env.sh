#!/usr/bin/env bash
# Create .venv-eval: Habibi-TTS baseline + scoring models (ASR, SIM, MOS).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv-eval ] || uv venv --python 3.14 .venv-eval
export VIRTUAL_ENV=$PWD/.venv-eval
# --refresh-package: wheels cached during a WSL VM restart were left truncated
uv pip install --refresh-package loguru --refresh-package boto3 --refresh-package botocore -r envs/eval-requirements.txt
# torch pins of these packages (<2.9) are incompatible with torch 2.15: install without deps.
uv pip install --no-deps "habibi-tts==0.1.3" "f5-tts==1.2.0" \
  "utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2.git"
uv pip freeze > envs/eval-freeze.txt
