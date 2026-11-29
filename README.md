<div align="center">

# 3D Foundation Models Are Blind to Time:<br>Training-Free Rolling-Shutter Self-Unrolling

[![Journal](https://img.shields.io/badge/Submitted%20to-Image%20and%20Vision%20Computing-0C7DBB?style=flat-square)](https://www.sciencedirect.com/journal/image-and-vision-computing)
![Status](https://img.shields.io/badge/Status-Under%20Review-orange?style=flat-square)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

</div>

This repository contains the official implementation, released results and reproduction scripts for the paper *3D Foundation Models Are Blind to Time: Training-Free Rolling-Shutter Self-Unrolling*, submitted to **Image and Vision Computing** (Elsevier) and currently under review.

## Abstract

Feed-forward 3D foundation models (VGGT, π³, Pi3X, Depth Anything 3, CUT3R) treat every frame as a global-shutter image, whereas most cameras read the image out row by row (rolling shutter, RS). We quantify how strongly rolling shutter degrades these models and show that their inter-frame motion estimate is nearly unaffected by it (bias gain *b* = 0.015 to 0.054). Building on this observation, we propose **self-unrolling**: the angular velocity is read off the model's own pose estimates, every image row is rectified with a rotation-only model, and the same frozen network is run again. The method requires no training and no IMU. The unknown line delay is estimated by **consensus calibration**, which maximises cross-view depth consistency pooled over several models.

## Main Results

| Model | RS penalty (TUM RS-VI, ATE) | Penalty recovered by self-unrolling | Bias gain *b* |
| :--- | :---: | :---: | :---: |
| VGGT | +73% | 71% | 0.046 |
| π³ | +64% | 91% | 0.026 |
| Pi3X | +86% | 83% | 0.015 |
| DA3 | +60% | 83% | 0.054 |

Self-unrolling also improves all 24 metric entries on the standard TUM fr1 / TUM-dynamics pose protocol and brings every model closer to its global-shutter output on real BS-RSC video. See [`docs/experiments.md`](docs/experiments.md) for all tables and figures.

## Repository Structure

```
src/         method (unroll.py), model interface (fm_models.py) and evaluation scripts
analysis/    result summaries
figures/     scripts that regenerate the paper figures
scripts/     model setup and one reproduction script per experiment
tools/       reproduce_tables.py: recomputes and checks the main tables
results/     released per-sequence results (JSON Lines)
data/        dataset download instructions
docs/        experiments.md: table / figure -> script -> result file
```

## Verifying the Reported Numbers (CPU only)

All tables and figures can be regenerated from the released results in a few seconds, without a GPU:

```bash
pip install numpy matplotlib opencv-python-headless

python tools/reproduce_tables.py      # Tables 1 to 6 and the bias gain, checked value by value
python figures/make_figs.py           # Figures 1, 3 and 5  ->  figures/out/
python figures/fig_method.py          # Figure 2
python figures/fig_qual.py            # Figure 4
python figures/fig_gain.py            # Figure 6
```

`tools/reproduce_tables.py` exits with status 0 only if every value matches the paper.

## Reproducing the Experiments (GPU)

```bash
conda create -n rsunroll python=3.11 && conda activate rsunroll
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt            # then: pip install --no-deps peft==0.21.2
bash scripts/setup_models.sh               # Pi3 / Pi3X, VGGT, DA3, CUT3R and DFRSC at the commits used
# Download the datasets as described in data/README.md
bash scripts/reproduce/01_tum_rsvi.sh      # ... through 13_runtime_qualitative_teaser.sh
```

Results are written to `runs/`; compare them with `python tools/reproduce_tables.py --results runs`. Experiments were run on a single NVIDIA A100 (80 GB). CUT3R and DFRSC checkpoints must be placed manually (see `scripts/setup_models.sh`).

## Usage on Your Own Video

```python
from fm_models import run          # PYTHONPATH must include src/ and the model repositories
from unroll import self_unroll

# images: list of HxWx3 uint8 RGB frames
# times:  capture time of each frame in seconds
# K:      3x3 camera intrinsics
outs = self_unroll('pi3', images, K, times, line_delay=20e-6, iters=1, full=True)

# outs[0]: base model output, outs[-1]: output after self-unrolling
```

## Citation

A BibTeX entry will be provided once the review process at Image and Vision Computing is complete.

## Acknowledgements

This work builds on the publicly released code and models of [VGGT](https://github.com/facebookresearch/vggt), [π³](https://github.com/yyfz/Pi3), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [CUT3R](https://github.com/CUT3R/CUT3R), [MapAnything](https://github.com/facebookresearch/map-anything) and [DFRSC](https://github.com/ljzycmd/DFRSC), and on the TUM RGB-D, TUM RS-VI, BS-RSC, Sintel and 7-Scenes datasets. We thank their authors for making them available.

## License

The code in this repository is released under the [MIT License](LICENSE). Datasets, third-party model code and checkpoints belong to their respective authors, remain under their own licenses, and are not redistributed here.
