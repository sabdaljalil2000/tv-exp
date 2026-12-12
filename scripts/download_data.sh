#!/usr/bin/env bash
# Download the public benchmarks into data/raw. Check each dataset's licence.
set -euo pipefail
mkdir -p data/raw
cd data/raw
[ -d BBQ ]   || git clone --depth 1 https://github.com/nyu-mll/BBQ.git
[ -d MBBQ ]  || { git clone https://github.com/Veranep/MBBQ.git && git -C MBBQ checkout -q edcf829; }
[ -d KoBBQ ] || git clone --depth 1 https://github.com/naver-ai/KoBBQ.git
# KoBBQ is also distributed on Hugging Face; uncomment if the repo does not contain the data:
# huggingface-cli download naver-ai/kobbq --repo-type dataset --local-dir KoBBQ_hf
cd ../..
echo
echo "Done. Next: python -m tvexp inspect --config configs/experiment.yaml"
echo "and fix any paths/field names in configs/datasets.yaml that are reported as missing."
