"""(1) Qualitative straight-line figure data on BS-RSC: for the sequence/frame with the largest RS effect, save the raw RS frame,
the self-unrolled frame (pi3 motion, model focal, consensus delay 20 us) and the GS twin.
(2) Runtime: wall-clock of base inference, self-unrolling (1 and 2 iterations, with/without neighbour frames) and DFRSC.
usage: python qual_runtime.py --out runs/qual_runtime"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, time, argparse, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run, focal_from_local
from unroll import self_unroll, to_t, omega_from_poses, unwarp_rot, downscale

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--root', default=ROOT + '/data/bsrsc')
ap.add_argument('--delay', type=float, default=20e-6); a = ap.parse_args(); _os.makedirs(a.out, exist_ok=True)

# ---------- (1) qualitative ----------
# pick the BS-RSC test sequence with the largest raw-RS ATE for pi3 (from the evaluation results)
res = {}
for f in glob.glob(ROOT + '/runs/bsrsc/bsrsc_pi3_*.jsonl'):
    for l in open(f):
        r = json.loads(l); res[r['seq']] = r['d0']['ate_rel'] - r['d2e-05']['ate_rel']
order = sorted(res, key=res.get, reverse=True)[:3]
print('candidate sequences (largest gain):', [(q, round(100 * res[q], 2)) for q in order], flush=True)
for rank, name in enumerate(order):
    split, scene = name.split('/')
    sd = glob.glob(f'{a.root}/**/{split}/{scene}', recursive=True)[0]
    fr = sorted(glob.glob(sd + '/RS/*'))
    rs = [cv2.imread(f)[:, :, ::-1].copy() for f in fr]; gs = [cv2.imread(f.replace('/RS/', '/GS/'))[:, :, ::-1].copy() for f in fr]
    n = len(rs); ts = np.arange(n) / 25.0; H, W = rs[0].shape[:2]
    r0 = run('pi3', torch.stack([to_t(x) for x in rs])); fx, fy = focal_from_local(r0['local_points'])
    sn = W / r0['local_points'].shape[2]; K = np.array([[fx * sn, 0, (W - 1) / 2], [0, fy * sn, (H - 1) / 2], [0, 0, 1]])
    Wv = omega_from_poses(r0['c2w'], ts)
    i = int(np.argmax([np.linalg.norm(w) for w in Wv[2:-2]])) + 2  # frame with the fastest rotation
    un = unwarp_rot(rs[i], K, Wv[i], a.delay)  # full-resolution unwarp with the model's own motion
    for tag, im in [('rs', rs[i]), ('ours', un), ('gs', gs[i])]:
        cv2.imwrite(f'{a.out}/qual{rank}_{scene}_f{i}_{tag}.png', im[:, :, ::-1])
    json.dump(dict(seq=name, frame=i, omega_deg_s=float(np.degrees(np.linalg.norm(Wv[i]))), K=K.tolist(), delay=a.delay),
              open(f'{a.out}/qual{rank}_{scene}.json', 'w'))
    print('saved', name, 'frame', i, 'omega deg/s', round(float(np.degrees(np.linalg.norm(Wv[i]))), 1), flush=True)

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
    T[f'{m}_self1'] = timed(lambda: self_unroll(m, ims, K, ts, a.delay, iters=1))
    T[f'{m}_self2'] = timed(lambda: self_unroll(m, ims, K, ts, a.delay, iters=2))
    dense = [x for x in ims for _ in range(2)]; tsd = np.repeat(ts, 2) + np.tile([0, 0.04], len(ts))
    T[f'{m}_self1_dense'] = timed(lambda: self_unroll(m, dense, K, tsd, a.delay, iters=1))
    print(m, {k: round(v, 2) for k, v in T.items() if k.startswith(m)}, flush=True)
# unwarp alone (CPU, per frame at model resolution)
imd, Kd, ld = downscale(ims, K, a.delay)
t = time.perf_counter(); [unwarp_rot(x, Kd, np.array([0.5, 0.5, 0.2]), ld) for x in imd]; T['unwarp_per_frame_cpu'] = (time.perf_counter() - t) / len(imd)
from dfrsc_wrap import correct
def dfr(): [correct(ims[max(i - 1, 0)], ims[i], ims[min(i + 1, len(ims) - 1)]) for i in range(len(ims))]
T['dfrsc_90frames'] = timed(dfr, reps=1)
T['gpu'] = torch.cuda.get_device_name(0); T['frames'] = len(ims); T['native_res'] = [H, W]
json.dump(T, open(f'{a.out}/runtime.json', 'w'), indent=1); print('RUNTIME', json.dumps(T), flush=True)
