#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu="${GPU:-T4}"
name="width-$(date +%s)-$$"
command -v colab >/dev/null || { echo 'Install google-colab-cli first'; exit 1; }
colab new -s "$name" --gpu "$gpu"
trap 'colab stop -s "$name"' EXIT
colab exec -s "$name" --timeout 300 -f gpu_course.py
colab download -s "$name" course_results.zip "results-$name.zip"
