#!/usr/bin/env bash
# Table 1 (TUM RS-VI twin GS/RS cameras), DFRSC column, cascade residual sweep (Table 4 / appendix G)
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_da3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_da3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_pi3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_pi3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_pi3x.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_pi3x.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_vggt.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --streams cam1d --resid 10,20,30 --out runs/casc_rsvi_vggt.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model cut3r --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_cut3r.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model cut3r --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_cut3r.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_da3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_da3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_pi3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_pi3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_pi3x.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_pi3x.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_vggt.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --streams cam1d --out runs/dfr_rsvi_vggt.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model cut3r --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_cut3r.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model cut3r --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_cut3r.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_da3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model da3 --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_da3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_pi3.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3 --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_pi3.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_pi3x.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model pi3x --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_pi3x.jsonl; done
for s in seq1 seq2 seq3 seq4 seq5; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_vggt.jsonl; done
for s in seq6 seq7 seq8 seq9 seq10; do python src/rs_eval.py --seq $RSU_ROOT/data/tumrs/dataset-$s --model vggt --clip 16 --stride 2 --hop 30 --self_iters 2 --out runs/rsvi_vggt.jsonl; done
