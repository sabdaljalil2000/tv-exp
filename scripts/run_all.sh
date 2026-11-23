#!/usr/bin/env bash
# Full pipeline for one or more models. Usage: bash scripts/run_all.sh qwen2.5-7b [llama3.1-8b ...]
set -euo pipefail
CFG=configs/experiment.yaml
python -m tvexp estimate --config $CFG
python -m tvexp run --config $CFG --models "$@"
python -m tvexp analyze --config $CFG --bootstrap 2000
