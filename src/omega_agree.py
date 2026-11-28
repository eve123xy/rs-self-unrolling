"""Diagnose cross-model agreement of camera angular velocity (camera frame) on BS-RSC GS frames.
Prints per-axis correlation and mean ratio between models' omega estimates."""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import omega_from_poses, to_t
M = ['pi3', 'pi3x', 'vggt', 'da3']
seqs = sorted(glob.glob(ROOT + '/data/bsrsc/BS-RSC/test/*/GS'))[:4]
W = {m: [] for m in M}
for d in seqs:
    fr = sorted(glob.glob(d + '/*'))[:50]; ims = [cv2.imread(f)[:, :, ::-1].copy() for f in fr]; ts = np.arange(len(ims)) / 25.0
    x = torch.stack([to_t(im) for im in ims])
    for m in M:
        r = run(m, x); W[m].append(np.array(omega_from_poses(r['c2w'], ts)))
        if d == seqs[0]: print(m, 'c2w[1] rot:\n', np.round(r['c2w'][1][:3, :3], 3), flush=True)
W = {m: np.concatenate(v) for m, v in W.items()}
for a in M:
    for b in M:
        if a < b:
            print(a, b, 'corr per axis', [round(float(np.corrcoef(W[a][:, k], W[b][:, k])[0, 1]), 3) for k in range(3)],
                  'norm ratio', round(float(np.linalg.norm(W[b], axis=1).mean() / np.linalg.norm(W[a], axis=1).mean()), 3), flush=True)
