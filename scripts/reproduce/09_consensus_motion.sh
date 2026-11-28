#!/usr/bin/env bash
# Appendix E (consensus motion across models)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/bsrsc_eval.py --model da3 --split test --omega models:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cm_bsrsc_da3_test.jsonl
python src/bsrsc_eval.py --model da3 --split test --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_da3_test.jsonl
python src/bsrsc_eval.py --model da3 --split val --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_da3_val.jsonl
python src/bsrsc_eval.py --model pi3 --split test --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_pi3_test.jsonl
python src/bsrsc_eval.py --model pi3 --split val --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_pi3_val.jsonl
python src/bsrsc_eval.py --model pi3x --split test --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_pi3x_test.jsonl
python src/bsrsc_eval.py --model pi3x --split val --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_pi3x_val.jsonl
python src/bsrsc_eval.py --model vggt --split test --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_vggt_test.jsonl
python src/bsrsc_eval.py --model vggt --split val --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,20e-6 --out runs/cmf_bsrsc_vggt_val.jsonl
python src/std_eval.py --dataset tum_fr1 --model da3 --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,45e-6 --out runs/cmf_fr1_da3.jsonl; python src/std_eval.py --dataset tum_dyn --model da3 --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,60e-6 --out runs/cmf_dyn_da3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3 --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,60e-6 --out runs/cmf_dyn_pi3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3x --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,60e-6 --out runs/cmf_dyn_pi3x.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,60e-6 --out runs/cmf_dyn_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,45e-6 --out runs/cmf_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3x --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,45e-6 --out runs/cmf_fr1_pi3x.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --dense 1 --iters 1 --omega modelsf:pi3,pi3x,vggt,da3 --delays 0,45e-6 --out runs/cmf_fr1_vggt.jsonl
python src/omega_agree.py
