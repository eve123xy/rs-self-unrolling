#!/usr/bin/env bash
# Fig. 6 and appendix B (bias gain b of every model)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/rs_gain.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model da3 --mult 4 --calib $RSU_ROOT/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml --out runs/gain_da3.jsonl
python src/rs_gain.py --seq data/tumrs/dataset-seq1 --model pi3 --mult 4 --out runs/gain_pi3.jsonl
python src/rs_gain.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model pi3x --mult 4 --calib $RSU_ROOT/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml --out runs/gain_pi3x.jsonl
python src/rs_gain.py --seq data/tumrs/dataset-seq1 --model vggt --mult 4 --out runs/gain_vggt.jsonl
