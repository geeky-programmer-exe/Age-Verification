#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

pip install -q --upgrade modal

modal token info >/dev/null 2>&1 || modal setup

modal volume create age-ver-work 2>/dev/null || true
modal volume ls ldc-data cmu_kids_LDC97S63/cmu_kids >/dev/null

modal deploy modal_app.py

modal run modal_app.py

rm -rf results_modal
modal volume get age-ver-work results results_modal
ls results_modal
