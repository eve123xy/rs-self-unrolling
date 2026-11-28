#!/usr/bin/env bash
# Table 4 / appendix G: DFRSC alone and DFRSC -> self-unrolling cascade on TUM and BS-RSC
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/bsrsc_eval.py --model da3 --split test --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_da3_test.jsonl
python src/bsrsc_eval.py --model da3 --split val --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_da3_val.jsonl
python src/bsrsc_eval.py --model pi3 --split test --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_pi3_test.jsonl
python src/bsrsc_eval.py --model pi3 --split val --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_pi3_val.jsonl
python src/bsrsc_eval.py --model pi3x --split test --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_pi3x_test.jsonl
python src/bsrsc_eval.py --model pi3x --split val --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_pi3x_val.jsonl
python src/bsrsc_eval.py --model vggt --split test --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_vggt_test.jsonl
python src/bsrsc_eval.py --model vggt --split val --pre dfrsc --delays 0,5e-6,10e-6,15e-6,20e-6,30e-6 --out runs/casc_bsrsc_vggt_val.jsonl
python src/std_eval.py --dataset tum_dyn --model da3 --dense 1 --pre dfrsc --iters 1 --delays 0,15e-6,30e-6,45e-6,60e-6 --out runs/casc_tum_dyn_da3.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --dense 1 --pre dfrsc --iters 1 --delays 0,15e-6,30e-6,45e-6,60e-6 --out runs/casc_tum_dyn_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model da3 --dense 1 --pre dfrsc --iters 1 --delays 0,15e-6,30e-6,45e-6,60e-6 --out runs/casc_tum_fr1_da3.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --dense 1 --pre dfrsc --iters 1 --delays 0,15e-6,30e-6,45e-6,60e-6 --out runs/casc_tum_fr1_vggt.jsonl
python src/std_eval.py --dataset tum_dyn --model da3 --delays 0 --pre dfrsc --out runs/dfr_dyn_da3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3 --delays 0 --pre dfrsc --out runs/dfr_dyn_pi3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3x --delays 0 --pre dfrsc --out runs/dfr_dyn_pi3x.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --delays 0 --pre dfrsc --out runs/dfr_dyn_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model da3 --delays 0 --pre dfrsc --out runs/dfr_fr1_da3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --delays 0 --pre dfrsc --out runs/dfr_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3x --delays 0 --pre dfrsc --out runs/dfr_fr1_pi3x.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --delays 0 --pre dfrsc --out runs/dfr_fr1_vggt.jsonl
for ds in tum_fr1 tum_dyn; do for m in pi3 pi3x; do python src/std_eval.py --dataset $ds --model $m --dense 1 --pre dfrsc --iters 1 --delays 0,15e-6,30e-6,45e-6,60e-6 --out runs/casc_${ds}_$m.jsonl; done; done
