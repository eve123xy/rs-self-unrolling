#!/usr/bin/env bash
# Table 2 (TUM fr1 / TUM-dynamics standard protocol, dense velocity), CUT3R rows, Table 5 ablations (sparse velocity, 6-DoF, RAFT)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/std_eval.py --dataset tum_dyn --model cut3r --dense 1 --iters 2 --delays 0,60e-6 --out runs/c3_dyn.jsonl
python src/std_eval.py --dataset tum_fr1 --model cut3r --dense 1 --iters 2 --delays 0,45e-6 --out runs/c3_fr1.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --dense 1 --omega flow --delays 0,45e-6,60e-6,75e-6 --out runs/flow_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --dense 1 --omega flow --delays 0,45e-6,60e-6,75e-6 --out runs/flow_fr1_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --mode 6dof --delays 0,45e-6,60e-6,75e-6 --out runs/std6_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --mode 6dof --delays 0,45e-6,60e-6,75e-6 --out runs/std6_fr1_vggt.jsonl
python src/std_eval.py --dataset tum_dyn --model da3 --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_dyn_da3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3 --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_dyn_pi3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3x --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_dyn_pi3x.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_dyn_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model da3 --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_fr1_da3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3x --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_fr1_pi3x.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --dense 1 --delays 0,45e-6,60e-6,75e-6 --out runs/stdD_fr1_vggt.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3 --delays 0,30e-6,45e-6,60e-6,75e-6,90e-6 --out runs/std_dyn_pi3.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --delays 0,30e-6,45e-6,60e-6,75e-6,90e-6 --out runs/std_dyn_vggt.jsonl
python src/std_eval.py --dataset tum_fr1 --model da3 --delays 0,45e-6,60e-6,75e-6 --out runs/std_fr1_da3.jsonl
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/std_eval.py --dataset tum_fr1 --model mapanything --delays 0,45e-6,60e-6,75e-6 --out runs/std_fr1_mapanything.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3 --delays 0,45e-6,60e-6,75e-6 --out runs/std_fr1_pi3.jsonl
python src/std_eval.py --dataset tum_fr1 --model pi3x --delays 0,45e-6,60e-6,75e-6 --out runs/std_fr1_pi3x.jsonl
python src/std_eval.py --dataset tum_fr1 --model vggt --delays 0,45e-6,60e-6,75e-6 --out runs/std_fr1_vggt.jsonl
