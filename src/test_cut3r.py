"""Minimal CUT3R run on 8 TUM fr1 frames (synchronous CUDA to locate device asserts)."""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import sys, glob, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t
fr = sorted(glob.glob(ROOT + '/data/tumrgbd/rgbd_dataset_freiburg1_xyz/rgb/*.png'))[:24:3]
x = torch.stack([to_t(cv2.imread(f)[:, :, ::-1].copy()) for f in fr]); print('input', x.shape, flush=True)
r = run('cut3r', x); print('ok', r['local_points'].shape, r['c2w'][1], flush=True)
