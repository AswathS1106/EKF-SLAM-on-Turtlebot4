#!/usr/bin/env bash
# Run the unit tests, then regenerate only the two parameterized offline reports.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$(cd ../.. && pwd)/validation"
mkdir -p "$out"
python3 -m unittest discover -s tests -v
export OPENBLAS_NUM_THREADS=1
python3 scripts/offline_test.py --config config/sim.yaml --layout slam_mixed --laps 1 --noise 0 | tee "$out/parameterized_noise_free.txt"
python3 scripts/offline_test.py --config config/sim.yaml --layout slam_mixed --laps 1 --noise 1 | tee "$out/parameterized_noisy.txt"
