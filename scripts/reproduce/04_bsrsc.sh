#!/usr/bin/env bash
# Table 3 (BS-RSC real RS/GS twin video, fully uncalibrated; consensus delay 20 us) incl. DFRSC column
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/bsrsc_eval.py --model da3 --split test --dfrsc 1 --out runs/bsrsc/bsrsc_da3_test.jsonl
python src/bsrsc_eval.py --model da3 --split val --dfrsc 1 --out runs/bsrsc/bsrsc_da3_val.jsonl
python src/bsrsc_eval.py --model pi3 --split test --dfrsc 1 --out runs/bsrsc/bsrsc_pi3_test.jsonl
python src/bsrsc_eval.py --model pi3 --split val --dfrsc 1 --out runs/bsrsc/bsrsc_pi3_val.jsonl
python src/bsrsc_eval.py --model pi3x --split test --dfrsc 1 --out runs/bsrsc/bsrsc_pi3x_test.jsonl
python src/bsrsc_eval.py --model pi3x --split val --dfrsc 1 --out runs/bsrsc/bsrsc_pi3x_val.jsonl
python src/bsrsc_eval.py --model vggt --split test --dfrsc 1 --out runs/bsrsc/bsrsc_vggt_test.jsonl
python src/bsrsc_eval.py --model vggt --split val --dfrsc 1 --out runs/bsrsc/bsrsc_vggt_val.jsonl
python src/bsrsc_eval.py --model cut3r --split test --delays 0,20e-6 --dfrsc 1 --out runs/bsrsc/bsrsc_cut3r_test.jsonl
python src/bsrsc_eval.py --model cut3r --split val --delays 0,20e-6 --dfrsc 1 --out runs/bsrsc/bsrsc_cut3r_val.jsonl
