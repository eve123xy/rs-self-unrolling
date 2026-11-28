#!/usr/bin/env bash
# Appendices C and D (self-distillation: teacher targets, LoRA training, evaluation of the students)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

# (C) TUM RGB-D student: teacher targets on 12 unlabeled TUM RGB-D sequences disjoint from all evaluation sequences
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg1_floor --delay 45e-6 --model pi3 --maxclips 100 --out data/distill/freiburg1_floor.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg1_plant --delay 45e-6 --model pi3 --maxclips 100 --out data/distill/freiburg1_plant.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg1_rpy --delay 45e-6 --model pi3 --maxclips 100 --out data/distill/freiburg1_rpy.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg1_teddy --delay 45e-6 --model pi3 --maxclips 100 --out data/distill/freiburg1_teddy.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg2_360_hemisphere --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg2_360_hemisphere.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg2_desk --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg2_desk.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg2_pioneer_360 --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg2_pioneer_360.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg2_rpy --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg2_rpy.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg2_xyz --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg2_xyz.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg3_long_office_household --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg3_long_office_household.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg3_nostructure_texture_near_withloop --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg3_nostructure_texture_near_withloop.npz
python src/make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg3_structure_texture_near --delay 60e-6 --model pi3 --maxclips 100 --out data/distill/freiburg3_structure_texture_near.npz
python src/distill.py --targets data/distill --steps 3000 --nframes 8 --accum 2 --out ckpt/pi3_rsd
# evaluation of the TUM RGB-D student (Table C.8, appendix D/H)
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/std_eval.py --dataset tum_dyn --model pi3_rsd --dense 1 --delays 0,60e-6 --out runs/stuD_tum_dyn.jsonl
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/std_eval.py --dataset tum_fr1 --model pi3_rsd --dense 1 --delays 0,60e-6 --out runs/stuD_tum_fr1.jsonl
for s in seq1 seq2 seq3 seq4 seq5; do RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3_rsd --clip 16 --stride 2 --hop 30 --self_iters 1 --out runs/stu_rsvi.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3_rsd --clip 16 --stride 2 --hop 30 --self_iters 1 --out runs/stu_rsvi.jsonl; done
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/std_eval.py --dataset sintel --model pi3_rsd --delays 0 --out runs/stu_sintel.jsonl; RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/sintel_rs.py --model pi3_rsd --mults 1,2 --out runs/stu_sintelrs.jsonl
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/std_eval.py --dataset tum_dyn --model pi3_rsd --delays 0 --out runs/stu_tum_dyn.jsonl
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd python src/std_eval.py --dataset tum_fr1 --model pi3_rsd --delays 0 --out runs/stu_tum_fr1.jsonl
# (D) per-camera TUM RS-VI student: targets on seq1-5, evaluated on held-out seq6-10
python src/make_targets_rsvi.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model pi3 --maxclips 150 --out $RSU_ROOT/data/distill_rsvi/seq1.npz
python src/make_targets_rsvi.py --seq $RSU_ROOT/data/tumrs/dataset-seq2 --model pi3 --maxclips 150 --out $RSU_ROOT/data/distill_rsvi/seq2.npz
python src/make_targets_rsvi.py --seq $RSU_ROOT/data/tumrs/dataset-seq3 --model pi3 --maxclips 150 --out $RSU_ROOT/data/distill_rsvi/seq3.npz
python src/make_targets_rsvi.py --seq $RSU_ROOT/data/tumrs/dataset-seq4 --model pi3 --maxclips 150 --out $RSU_ROOT/data/distill_rsvi/seq4.npz
python src/make_targets_rsvi.py --seq $RSU_ROOT/data/tumrs/dataset-seq5 --model pi3 --maxclips 150 --out $RSU_ROOT/data/distill_rsvi/seq5.npz
python src/distill.py --targets $RSU_ROOT/data/distill_rsvi --steps 1000 --lr 3e-5 --nframes 8 --accum 2 --out $RSU_ROOT/ckpt/pi3_rsd_rsvi2
for s in seq6 seq7 seq8 seq9 seq10; do RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rsvi2_best python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3_rsd --clip 16 --stride 2 --hop 30 --self_iters 1 --out runs/stu2_rsvi.jsonl; done
