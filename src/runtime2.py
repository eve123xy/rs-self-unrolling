"""Runtime of two self-unrolling iterations with neighbor frames (last row of the runtime table), with the base model
timed in the same run. usage: python src/runtime2.py --out runs/runtime"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, time, argparse, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run, focal_from_local
from unroll import self_unroll, to_t, omega_from_poses, unwarp_rot, downscale

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--root', default=ROOT + '/data/bsrsc')
ap.add_argument('--delay', type=float, default=20e-6); a = ap.parse_args(); _os.makedirs(a.out, exist_ok=True)

# ---------- (2) runtime ----------
# 90-frame clip (like the TUM protocol); BS-RSC frames resized to the model resolution internally
seq = sorted(glob.glob(f'{a.root}/**/test/*', recursive=True))[0]
fr = sorted(glob.glob(seq + '/RS/*'))[:45]
ims = [cv2.imread(f)[:, :, ::-1].copy() for f in fr]
ims = (ims * 2)[:90]; ts = np.arange(len(ims)) / 25.0
H, W = ims[0].shape[:2]; K = np.array([[1500., 0, W / 2], [0, 1500., H / 2], [0, 0, 1]])
def timed(fn, reps=3):
    fn(); torch.cuda.synchronize(); out = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); out.append(time.perf_counter() - t)
    return float(np.median(out))
T = {}
for m in ['pi3', 'vggt']:
    T[f'{m}_base'] = timed(lambda: run(m, torch.stack([to_t(x) for x in ims])))
    dense = [x for x in ims for _ in range(2)]; tsd = np.repeat(ts, 2) + np.tile([0, 0.04], len(ts))
    T[f'{m}_self2_dense'] = timed(lambda: self_unroll(m, dense, K, tsd, a.delay, iters=2))
    print(m, {k: round(v, 2) for k, v in T.items() if k.startswith(m)}, flush=True)
T['gpu'] = torch.cuda.get_device_name(0)
json.dump(T, open(f'{a.out}/runtime2.json', 'w'), indent=1); print('RUNTIME2', json.dumps(T), flush=True)
