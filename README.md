# 3D Foundation Models Are Blind to Time: Training-Free Rolling-Shutter Self-Unrolling

Code, results and paper source for our CVPR 2027 submission (#27159).

Feed-forward 3D foundation models (VGGT, π³, Pi3X, Depth Anything 3, CUT3R) assume that every frame is captured at a single instant, but most real cameras read the image out row by row with a **rolling shutter (RS)**. This repository contains:

- the measurement of how much RS hurts these models (twin global-/rolling-shutter cameras, dose-response sweeps, standard benchmarks);
- the analysis of the **dissociation** we find: RS corrupts per-frame geometry, but the models' inter-frame motion stays almost unbiased (measured *bias gain* 0.015–0.054);
- **self-unrolling**, a training-free correction: read the camera's angular velocity off the model's own poses, undo the row-wise distortion of the inputs, and re-infer; the unknown line delay is self-calibrated by multi-model consensus;
- comparisons with gyroscope-based correction, optical flow (RAFT) and a learned RS-correction network (DFRSC), and their cascade.

> **Status:** submitted to CVPR 2027. Private repository — please do not distribute.

---

## Repository layout

```
src/                 core method and evaluation code
  fm_models.py         unified wrapper: run(name, images) -> point maps, confidence, camera-to-world poses
                       (pi3, pi3x, vggt, da3, cut3r, mapanything, distilled students)
  unroll.py            self-unrolling: velocity from poses, row-wise unwarp (rotation-only / 6-DoF),
                       consensus-motion option, calibration scores
  rs_eval.py           TUM RS-VI twin-camera evaluation (GS / RS / gyro / self-unrolled / DFRSC / cascade)
  std_eval.py          standard TUM RGB-D / TUM-dynamics / Sintel / Bonn pose protocol (evo)
  bsrsc_eval.py        BS-RSC real beam-splitter RS/GS evaluation (fully uncalibrated)
  rs_synth.py          synthetic-RS dose-response sweep
  rs_gain.py           bias-gain measurement (core analysis)
  dfrsc_wrap.py        learned RS-correction baseline (DFRSC, CVPR'24, official weights)
  distill.py           per-camera self-distillation (LoRA) from self-unrolled targets
  distill_rs.py        line-delay-randomised distillation (negative result, supplementary)
  make_targets*.py     teacher-target generation for distillation
  ana_*.py, summ_*.py  analysis scripts (bias gain, leave-one-sequence-out calibration, BS-RSC tables, ...)
figures/             scripts that produce every figure in the paper from results/
results/             raw per-clip / per-sequence results (JSON lines) behind every table and figure
paper/               LaTeX source (CVPR template), figures, bibliography,
                     paper.pdf (main) and supplementary.pdf as submitted
docs/research_log.md full chronological research log: every experiment, number and decision
```

## Setup

Tested with Python 3.11 and PyTorch 2.5 (CUDA 12.4).

```bash
pip install -r requirements.txt
```

The 3D foundation models are used through their official code and checkpoints. Clone them into `repos/` (or set `PYTHONPATH`):

| Model | Code | Checkpoint |
|---|---|---|
| π³ / Pi3X | https://github.com/yyfz/Pi3 | `yyfz233/Pi3`, `yyfz233/Pi3X` (Hugging Face) |
| VGGT | https://github.com/facebookresearch/vggt | `facebook/VGGT-1B` |
| Depth Anything 3 | https://github.com/ByteDance-Seed/Depth-Anything-3 | `depth-anything/DA3-LARGE-1.1` |
| CUT3R | https://github.com/CUT3R/CUT3R | `cut3r_512_dpt_4_64.pth` → `ckpt/` |
| DFRSC (baseline) | https://github.com/ljzycmd/DFRSC | `dfrsc_3f_bsrsc.pth` → `repos/DFRSC/ckpt/` |

`RSU_ROOT` (default `.`) is the working directory that contains `src/`, `repos/`, `ckpt/`, `data/` and `runs/`.

**CUT3R note.** CUT3R gives its pose token the position −1. Without the compiled `curope` CUDA kernel, its pure-PyTorch RoPE fallback indexes out of range. `fm_models.py` patches the fallback to compute angles directly (identical to the CUDA kernel), so no compilation is required.

## Data

| Dataset | Use | Source |
|---|---|---|
| TUM RS-VI | twin GS/RS cameras + IMU + mocap (causal study, dose-response, bias gain) | https://cvg.cit.tum.de/data/datasets/rolling-shutter-dataset |
| TUM RGB-D (fr1) / TUM-dynamics (fr3) | standard pose protocol (Kinect, RS) | https://cvg.cit.tum.de/data/datasets/rgbd-dataset |
| BS-RSC | real outdoor beam-splitter RS/GS video | https://github.com/ljzycmd/BSRSC |
| Sintel | GS negative control, synthetic RS | http://sintel.is.tue.mpg.de |

Place them under `data/` (`data/tumrs/dataset-seqX`, `data/tumrgbd/rgbd_dataset_*`, `data/bsrsc/BS-RSC/{train,val,test}`, `data/sintel`).

## Reproducing the main results

```bash
# Twin-camera causal study (Table 1): GS / RS / gyro / self-unrolled, per sequence
python src/rs_eval.py --seq data/tumrs/dataset-seq1 --model pi3 --clip 16 --stride 2 --hop 30 --out runs/rsvi_pi3.jsonl
#   + learned baseline and cascade:   --streams cam1d --resid 10,20,30

# Standard TUM protocol (Table 2), consensus line delays 45 us (fr1) / 60 us (dyn)
python src/std_eval.py --dataset tum_fr1 --model pi3 --dense 1 --delays 0,45e-6 --out runs/std_fr1_pi3.jsonl
#   + cascade with DFRSC:             --pre dfrsc --delays 0,15e-6,30e-6,45e-6,60e-6

# Real outdoor video (BS-RSC, Table 3), fully uncalibrated
python src/bsrsc_eval.py --model pi3 --split test --delays 0,20e-6 --dfrsc 1 --out runs/bsrsc_pi3_test.jsonl

# Bias gain (core analysis, Fig. 5)
python src/rs_gain.py --seq data/tumrs/dataset-seq1 --model pi3 --mult 4 --out runs/gain_pi3.jsonl
python src/ana_gain.py results/gain_*.jsonl

# Dose-response (Fig. 3)
python src/rs_synth.py --seq data/tumrs/dataset-seq1 --model pi3 --mults 1,2,4,8 --dfrsc 1 --out runs/rs_synth_seq1_pi3.jsonl

# Leave-one-sequence-out calibration
python src/ana_loso.py
```

All figures are regenerated from `results/` with:

```bash
python -c "import figures.make_figs as M; M.fig_teaser(); M.fig_dose(); M.fig_delay()"
python figures/fig_gain.py
python figures/fig_method.py
```

(run from the repository root; the scripts write into `paper/fig/`).

## Key results (ATE, % of trajectory length, TUM RS-VI, all 10 sequences)

| Model | GS camera | RS camera | + gyro | + DFRSC | + self-unrolling |
|---|---|---|---|---|---|
| VGGT | 1.51 | 2.61 | 1.80 | 1.91 | 1.83 |
| π³ | 1.38 | 2.25 | 1.41 | 1.45 | 1.45 |
| Pi3X | 1.13 | 2.11 | 1.29 | 1.38 | 1.30 |
| DA3 | 1.51 | 2.42 | 1.65 | 1.52 | 1.66 |
| CUT3R | 4.42 | 5.71 | 4.62 | 4.69 | 4.59 |

See the paper and `docs/research_log.md` for all benchmarks, ablations, negative results and limitations.

## Building the paper

```bash
cd paper && latexmk -pdf main.tex
```

## License

All rights reserved. This code is shared privately for review and collaboration only.
