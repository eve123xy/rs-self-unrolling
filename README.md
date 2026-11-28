# 3D Foundation Models Are Blind to Time: Training-Free Rolling-Shutter Self-Unrolling

[![Journal](https://img.shields.io/badge/Submitted%20to-Image%20and%20Vision%20Computing-0C7DBB?style=flat-square)](https://www.sciencedirect.com/journal/image-and-vision-computing)
![Status](https://img.shields.io/badge/Status-Under%20Review-orange?style=flat-square)

> Submitted to **Image and Vision Computing (IVC)**, Elsevier. Currently under review.

Code and results for the paper. Feed-forward 3D foundation models (VGGT, π³, Pi3X, Depth Anything 3, CUT3R) treat every
frame as a global-shutter image, but most cameras read the image out row by row (rolling shutter, RS). We measure how
much RS hurts these models, show that their inter-frame motion estimate is almost unaffected by RS (bias gain
b = 0.015–0.054), and use that motion to correct the input: **self-unrolling** reads the angular velocity off the
model's own poses, rectifies every image row (rotation-only), and runs the same frozen model again. No training, no IMU;
the unknown line delay is calibrated by cross-view depth consistency pooled over several models (consensus calibration).

```
src/                 method, evaluation and analysis code
  unroll.py            self-unrolling: velocity from poses, row-wise unwarp (rotation-only / 6-DoF), calibration scores
  fm_models.py         unified wrapper run(name, images) -> point maps, confidence, camera poses
                       (pi3, pi3x, vggt, da3, cut3r, mapanything, distilled students)
  rs_eval.py           TUM RS-VI twin GS/RS cameras            std_eval.py     TUM fr1 / TUM-dynamics / Sintel protocol
  bsrsc_eval.py        BS-RSC real RS/GS video                 rs_synth.py     synthetic-RS dose-response
  rs_gain.py           bias-gain measurement                   tum_eval.py     line-delay sweep
  dfrsc_wrap.py        learned RS-correction baseline (DFRSC)  mvrecon_eval.py 7-Scenes point maps
  make_targets*.py, distill*.py   self-distillation           sintel_rs.py    synthetic RS on Sintel (depth)
  qual_runtime.py, runtime2.py    qualitative frames, runtime
  ana_*.py, cmp_rsvi.py           analyses behind the tables (BS-RSC, bias gain, leave-one-sequence-out, students)
analysis/            summary printers for every result type
figures/             scripts that redraw every figure of the paper from results/
scripts/setup_models.sh          third-party model code at the exact commits used
scripts/reproduce/NN_*.sh        the exact commands of the runs behind the released results, one file per experiment
tools/reproduce_tables.py        recomputes the main tables from results/ and checks them against the paper
results/             released per-clip / per-sequence results (JSON lines) behind every table and figure
configs/             7-Scenes keyframe split
data/README.md       dataset download and layout
docs/experiments.md  index: paper table/figure -> run script -> result files -> analysis command
docs/original_job_commands.txt   every command found in the cluster job logs
```

## 1. Check the numbers (CPU only, seconds)

```bash
pip install numpy matplotlib opencv-python-headless
python tools/reproduce_tables.py      # Tables 1-6 and the bias gain, compared value by value with the paper
python figures/make_figs.py           # Figs. 1, 3, 5   -> figures/out/
python figures/fig_method.py          # Fig. 2
python figures/fig_qual.py            # Fig. 4
python figures/fig_gain.py            # Fig. 6
```

`tools/reproduce_tables.py` exits with status 0 only if every checked value matches the printed one. The redrawn figures
(Figs. 1-3, 5, 6) are pixel-identical to the ones in the paper; Fig. 4 differs only by JPEG re-encoding.

## 2. Re-run the experiments (GPU)

```bash
conda create -n rsunroll python=3.11 && conda activate rsunroll
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt            # peft: pip install --no-deps peft==0.21.2
bash scripts/setup_models.sh               # Pi3/Pi3X, VGGT, DA3, CUT3R, DFRSC at the commits used in the paper
# download the datasets as described in data/README.md
bash scripts/reproduce/01_tum_rsvi.sh      # ... 13_runtime_qualitative_teaser.sh
```

Each script writes JSON lines to `runs/` with the same names as the files in `results/`; point the analysis commands at
`runs/` (e.g. `python tools/reproduce_tables.py --results runs`) to compare. The experiments were run on single
NVIDIA A100 (80 GB) and L40S GPUs; training the TUM RGB-D student in `08_self_distillation.sh` takes about 2 hours on one A100.
Hugging Face checkpoints are downloaded on first use; CUT3R and DFRSC checkpoints are placed manually (see
`scripts/setup_models.sh`). Set `RSU_ROOT` if data, checkpoints and repositories live outside the repository.

Minimal use of the method on your own video:

```python
import numpy as np
from fm_models import run                      # PYTHONPATH must contain src/ and the model repositories
from unroll import self_unroll
# images: list of HxWx3 uint8 RGB frames of a video; times: capture time of each frame (s); K: 3x3 intrinsics
outs = self_unroll('pi3', images, K, times, line_delay=20e-6, iters=1, full=True)
# outs[0] = base model, outs[-1] = after self-unrolling; each is the model output dict ('c2w', point maps, ...)
# plus the angular velocity 'omega' used for the correction
```

## Main results

| | RS penalty (TUM RS-VI, ATE) | self-unrolling, share of the penalty recovered | bias gain b |
|---|---|---|---|
| VGGT | +73% | 71% | 0.046 |
| π³ | +64% | 91% | 0.026 |
| Pi3X | +86% | 83% | 0.015 |
| DA3 | +60% | 83% | 0.054 |

On the standard TUM fr1 / TUM-dynamics pose protocol, self-unrolling improves all 24 metric entries of the four
multi-view models; on real BS-RSC video it brings every model closer to its own global-shutter output without any
calibration target, IMU or ground truth; after the learned DFRSC network it removes the remaining distortion
(the cascade is best on all averaged metrics). See `docs/experiments.md` for every table and figure.

## License

The code is released under the [MIT License](LICENSE). Datasets, third party model code and checkpoints belong to their respective authors, keep their own licenses, and are not redistributed here.

If you use this code, please cite the paper (citation will be added once the review at Image and Vision Computing is complete).
