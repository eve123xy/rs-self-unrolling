#!/usr/bin/env bash
# Appendix I (TUM-dynamics video depth, 7-Scenes point maps, ADVIO attempt)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/prep_7scenes.py --zipdir data/7scenes_zip --seqmap configs/7scenes_kf40.json --out data/7scenes_npz
python src/advio_eval.py --zip data/advio/advio-05.zip --model pi3 --maxclips 6 --readouts 15,30 --out runs/advtest2.jsonl
python src/advio_eval.py --zip data/advio/advio-01.zip --model pi3 --maxclips 4 --readouts 30 --gtconv gl --out runs/advtest_gl.jsonl
python src/advio_eval.py --zip data/advio/advio-01.zip --model pi3 --maxclips 4 --readouts 30 --gtconv opencv --out runs/advtest_opencv.jsonl
python src/mvrecon_eval.py --npzdir $RSU_ROOT/data/7scenes_npz --model da3 --delays 0,45e-6,60e-6 --out runs/mv7_da3.jsonl
python src/mvrecon_eval.py --npzdir $RSU_ROOT/data/7scenes_npz --model pi3 --delays 0,45e-6,60e-6 --out runs/mv7_pi3.jsonl
python src/mvrecon_eval.py --npzdir $RSU_ROOT/data/7scenes_npz --model pi3x --delays 0,45e-6,60e-6 --out runs/mv7_pi3x.jsonl
python src/mvrecon_eval.py --npzdir $RSU_ROOT/data/7scenes_npz --model vggt --delays 0,45e-6,60e-6 --out runs/mv7_vggt.jsonl
python src/std_eval.py --dataset tum_dyn --model da3 --dense 1 --delays 0,60e-6 --out runs/vd_dyn_da3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3 --dense 1 --delays 0,60e-6 --out runs/vd_dyn_pi3.jsonl
python src/std_eval.py --dataset tum_dyn --model pi3x --dense 1 --delays 0,60e-6 --out runs/vd_dyn_pi3x.jsonl
python src/std_eval.py --dataset tum_dyn --model vggt --dense 1 --delays 0,60e-6 --out runs/vd_dyn_vggt.jsonl
