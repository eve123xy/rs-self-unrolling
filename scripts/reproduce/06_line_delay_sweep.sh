#!/usr/bin/env bash
# Fig. 5 (line delay is a camera constant: delay sweep on five TUM fr1 sequences)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_360 --model pi3 --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_360_pi3.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_360 --model vggt --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_360_vggt.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_desk2 --model pi3 --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_desk2_pi3.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_desk2 --model vggt --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_desk2_vggt.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_desk --model pi3 --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_desk_pi3.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_desk --model vggt --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_desk_vggt.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_room --model pi3 --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_room_pi3.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_room --model vggt --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_room_vggt.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_xyz --model pi3 --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_xyz_pi3.jsonl
python src/tum_eval.py --seq data/tumrgbd/rgbd_dataset_freiburg1_xyz --model vggt --delays=-30e-6,0,30e-6,45e-6,60e-6,75e-6,90e-6,120e-6 --out runs/sw_xyz_vggt.jsonl
