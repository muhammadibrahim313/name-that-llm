#!/usr/bin/env bash
# Download the Name That LLM competition files into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="${KAGGLE:-$( [ -x .venv/bin/kaggle ] && echo .venv/bin/kaggle || echo kaggle )}"
mkdir -p data
"$KAGGLE" competitions download -c name-that-llm -p data
unzip -o -q data/name-that-llm.zip -d data
rm data/name-that-llm.zip
ls -la data
