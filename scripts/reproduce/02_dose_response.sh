#!/usr/bin/env bash
# Fig. 3 (synthetic RS on the GS camera, 1-8x), DFRSC curves, border-replication control
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

RS_BORDER=replicate python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model pi3 --mults 1,2,4,8 --dfrsc 1 --out runs/rs_synthR_seq1_pi3.jsonl
RS_BORDER=replicate python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model vggt --mults 1,2,4,8 --dfrsc 1 --out runs/rs_synthR_seq1_vggt.jsonl
python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model pi3 --mults 1,2,4,8 --dfrsc 1 --base 0 --out runs/rs_synth_dfr_seq1_pi3.jsonl
python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model vggt --mults 1,2,4,8 --dfrsc 1 --base 0 --out runs/rs_synth_dfr_seq1_vggt.jsonl
python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model da3 --mults 1,2,4,8 --dfrsc 1 --out runs/rs_synth_seq1_da3.jsonl
python src/rs_synth.py --seq data/tumrs/dataset-seq1 --model pi3 --mults 1,2,4,8 --out runs/rs_synth_seq1_pi3.jsonl
python src/rs_synth.py --seq $RSU_ROOT/data/tumrs/dataset-seq1 --model pi3x --mults 1,2,4,8 --dfrsc 1 --out runs/rs_synth_seq1_pi3x.jsonl
python src/rs_synth.py --seq data/tumrs/dataset-seq1 --model vggt --mults 1,2,4,8 --out runs/rs_synth_seq1_vggt.jsonl
