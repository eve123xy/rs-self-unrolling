#!/usr/bin/env bash
# Appendix H (Sintel: negative control on GS renders and synthetic-RS geometry)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/std_eval.py --dataset sintel --model da3 --delays 0,30e-6,60e-6,90e-6 --out runs/sintel_da3.jsonl
python src/std_eval.py --dataset sintel --model pi3 --delays 0,30e-6,60e-6,90e-6 --out runs/sintel_pi3.jsonl
python src/std_eval.py --dataset sintel --model pi3x --delays 0,30e-6,60e-6,90e-6 --out runs/sintel_pi3x.jsonl
python src/std_eval.py --dataset sintel --model vggt --delays 0,30e-6,60e-6,90e-6 --out runs/sintel_vggt.jsonl
python src/sintel_rs.py --model da3 --mults 1,2 --out runs/sintelrs_da3.jsonl
python src/sintel_rs.py --model pi3 --mults 1,2 --out runs/sintelrs_pi3.jsonl
python src/sintel_rs.py --model pi3x --mults 1,2 --out runs/sintelrs_pi3x.jsonl
python src/sintel_rs.py --model vggt --mults 1,2 --out runs/sintelrs_vggt.jsonl
