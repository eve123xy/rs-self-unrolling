#!/usr/bin/env bash
# Fig. 1 teaser data, Fig. 4 qualitative frames and Table 6 runtime
# Exact commands of the jobs behind the released results (paths made relative). Run from the repository root after
# scripts/setup_models.sh and the dataset preparation in data/README.md. Each command writes JSON lines to runs/;
# the released copies of these files are in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RSU_ROOT="${RSU_ROOT:-$PWD}"
export PYTHONPATH="$RSU_ROOT/repos/Pi3:$RSU_ROOT/repos/vggt:$RSU_ROOT/repos/map-anything:$RSU_ROOT/repos/Depth-Anything-3/src:$RSU_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs runs/bsrsc

python src/dump_teaser.py --seq $RSU_ROOT/data/tumrs/dataset-seq10 --s0 870 --model pi3 --out runs/teaser_seq10_870.npz; python src/dump_teaser.py --seq $RSU_ROOT/data/tumrs/dataset-seq9 --s0 330 --model pi3 --out runs/teaser_seq9_330.npz
python src/qual_runtime.py --out runs/qual_runtime
python src/runtime2.py --out runs/runtime
