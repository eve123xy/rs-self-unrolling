#!/usr/bin/env bash
# Appendix F (line-delay-randomised distillation, negative result)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/make_targets_gs.py --source bsrsc --root data/bsrsc --split train --hop 5 --out data/distill_gs/bsrsc.npz
python src/make_targets_gs.py --source rsvi --seqs seq1,seq2,seq3,seq4,seq5 --hop 10 --maxclips 150 --out data/distill_gs/rsvi.npz
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/distill_rs.py --targets data/distill_gs --steps 3000 --lr 5e-5 --out ckpt/pi3_rsd_rand
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rand_best python src/std_eval.py --dataset tum_dyn --model pi3_rsd --dense 1 --iters 1 --delays 0,60e-6 --out runs/drs_dyn.jsonl
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rand_best python src/std_eval.py --dataset tum_fr1 --model pi3_rsd --dense 1 --iters 1 --delays 0,45e-6 --out runs/drs_fr1.jsonl
for s in seq6 seq7 seq8 seq9 seq10; do RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rand_best python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3_rsd --clip 16 --stride 2 --hop 30 --self_iters 1 --out runs/drs_rsvi.jsonl; done
RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rand_best python src/std_eval.py --dataset sintel --model pi3_rsd --delays 0 --out runs/drs_sintel.jsonl
for sp in test val; do RSD_CKPT=$RSU_ROOT/ckpt/pi3_rsd_rand_best python src/bsrsc_eval.py --model pi3_rsd --ref_model pi3 --split $sp --delays 0,20e-6 --out runs/drs_bsrsc_$sp.jsonl; done
