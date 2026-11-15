"""Crux test: recover gravity (scale + direction) from a video via a 4D foundation model + point tracks.

pipeline: frames -> Pi3X (world points, c2w) ; CoTracker3 (2D tracks) -> lift tracks to 3D world (recon units)
-> per-track constant-acceleration fit over sliding windows -> RANSAC for a shared acceleration vector a*.
If recon were metric, |a*| = 9.81 m/s^2.  scale_phys = 9.81/|a*|  (metres per recon unit).

usage: python gfit.py --video X.mp4 [--fps F] [--t0 s --t1 s] [--maxf 64] [--out res.npz] [--query x,y (first frame px)]
"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import argparse, json, os, sys, math
import numpy as np, torch, cv2

sys.path.insert(0, ROOT + '/repos/Pi3')
G = 9.81


def load_frames(path, t0=0.0, t1=None, maxf=64, fps=None):
    if os.path.isdir(path):
        fs = sorted(f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg')))
        ims = [cv2.imread(os.path.join(path, f))[:, :, ::-1] for f in fs]
        vfps = fps or 30.0
    else:
        cap = cv2.VideoCapture(path); vfps = fps or cap.get(cv2.CAP_PROP_FPS); ims = []
        while True:
            ok, f = cap.read()
            if not ok: break
            ims.append(f[:, :, ::-1])
    n = len(ims); i0 = int(round(t0 * vfps)); i1 = n if t1 is None else min(n, int(round(t1 * vfps)))
    idx = np.arange(i0, i1)
    stride = max(1, int(math.ceil(len(idx) / maxf)))
    idx = idx[::stride]
    times = idx / vfps
    return [ims[i] for i in idx], times, vfps


def to_tensor(ims, long_side=518):
    h, w = ims[0].shape[:2]; s = long_side / max(h, w)
    H = int(round(h * s / 14)) * 14; W = int(round(w * s / 14)) * 14
    arr = np.stack([cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) for im in ims]).astype(np.float32) / 255.
    return torch.from_numpy(arr).permute(0, 3, 1, 2), (H, W)


_MODELS = {}


@torch.no_grad()
def run_pi3(imgs, dev, model_name='pi3x'):
    if model_name in _MODELS:
        m = _MODELS[model_name]
    elif model_name == 'pi3x':
        from pi3.models.pi3x import Pi3X
        m = Pi3X.from_pretrained('yyfz233/Pi3X').to(dev).eval()
    else:
        from pi3.models.pi3 import Pi3
        m = Pi3.from_pretrained('yyfz233/Pi3').to(dev).eval()
    _MODELS[model_name] = m
    dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.amp.autocast('cuda', dtype=dt):
        r = m(imgs[None].to(dev))
    out = {k: (v[0].float().cpu().numpy() if torch.is_tensor(v) else v) for k, v in r.items()}
    out['conf'] = 1 / (1 + np.exp(-out['conf'][..., 0]))
    return out


@torch.no_grad()
def run_cotracker(imgs, dev, grid=40, queries=None):
    ct = torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline').to(dev)
    v = (imgs[None] * 255.).to(dev)
    if queries is not None:
        q = torch.tensor(queries, dtype=torch.float32, device=dev)[None]  # (1,N,3) t,x,y
        tr, vis = ct(v, queries=q)
    else:
        tr, vis = ct(v, grid_size=grid)
    del ct; torch.cuda.empty_cache()
    return tr[0].cpu().numpy(), vis[0].cpu().numpy()  # (T,N,2), (T,N)


def bilinear(P, xy):
    H, W = P.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1.001); y = np.clip(xy[:, 1], 0, H - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); dx = (x - x0)[:, None]; dy = (y - y0)[:, None]
    return (P[y0, x0] * (1 - dx) * (1 - dy) + P[y0, x0 + 1] * dx * (1 - dy) + P[y0 + 1, x0] * (1 - dx) * dy + P[y0 + 1, x0 + 1] * dx * dy)


def lift(points, conf, tracks, vis):
    T, N = vis.shape
    X = np.full((T, N, 3), np.nan); C = np.zeros((T, N))
    for t in range(T):
        X[t] = bilinear(points[t], tracks[t]); C[t] = bilinear(conf[t][..., None], tracks[t])[:, 0]
    X[~vis.astype(bool)] = np.nan
    return X, C


def quad_fit(t, x, w=None):
    """x(t)=p+v t+0.5 a t^2, weighted LS; returns a(3), rms residual"""
    A = np.stack([np.ones_like(t), t, 0.5 * t * t], 1)
    if w is None: w = np.ones_like(t)
    sw = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A * sw, x * sw, rcond=None)
    res = x - A @ coef
    return coef[2], float(np.sqrt((res ** 2).sum(1).mean())), coef


def estimate_gravity(X, C, times, scene_scale, wins=(6, 8, 10), motion_thr=0.03, iters=3000, seed=0, max_rms=0.01):
    """Sliding-window constant-acceleration fits on every moving 3D track; RANSAC for a shared acceleration
    vector a* (recon units/s^2). Windows must move > motion_thr*scene_scale and fit a parabola with
    rms < max_rms*scene_scale. Returns dict(a, norm, ninl, ncand)."""
    T, N, _ = X.shape
    cand = []
    for i in range(N):
        ok = np.isfinite(X[:, i, 0])
        for L in wins:
            for s0 in range(0, T - L + 1, max(1, L // 3)):
                sl = slice(s0, s0 + L)
                if not ok[sl].all(): continue
                xi = X[sl, i]; ti = times[sl] - times[s0]
                disp = np.linalg.norm(xi[-1] - xi[0])
                if disp < motion_thr * scene_scale: continue
                a, rms, coef = quad_fit(ti, xi, C[sl, i])
                if rms > max_rms * scene_scale: continue
                cand.append(dict(i=i, s0=s0, L=L, a=a, rms=rms / scene_scale, disp=disp / scene_scale))
    if len(cand) < 3:
        return dict(ok=False, ncand=len(cand))
    A = np.stack([c['a'] for c in cand])
    rng = np.random.default_rng(seed); best = None
    for _ in range(iters):
        g = A[rng.integers(len(A))]; ng = np.linalg.norm(g)
        if ng < 1e-9: continue
        inl = np.linalg.norm(A - g, axis=1) < 0.2 * ng
        # prefer consensus sets spanning several distinct tracks
        score = len(set(c['i'] for c, m in zip(cand, inl) if m))
        if best is None or score > best[0]: best = (score, inl)
    inl = best[1]
    g = np.median(A[inl], 0)
    return dict(ok=True, a=g, norm=float(np.linalg.norm(g)), ninl=int(inl.sum()), ntracks=best[0], ncand=len(cand))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True); ap.add_argument('--fps', type=float, default=None)
    ap.add_argument('--t0', type=float, default=0.0); ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--maxf', type=int, default=64); ap.add_argument('--grid', type=int, default=40)
    ap.add_argument('--model', default='pi3x'); ap.add_argument('--out', default=None)
    ap.add_argument('--query', default=None, help='x,y;x,y in ORIGINAL first-frame pixels')
    a = ap.parse_args()
    dev = 'cuda'
    ims, times, vfps = load_frames(a.video, a.t0, a.t1, a.maxf, a.fps)
    imgs, (H, W) = to_tensor(ims)
    print(f'frames={len(ims)} fps={vfps:.2f} dt={times[1]-times[0]:.4f}s res={W}x{H}', flush=True)
    r = run_pi3(imgs, dev, a.model)
    pts = r['points']; conf = r['conf']
    q = None
    if a.query:
        h0, w0 = ims[0].shape[:2]
        q = [[0, float(p.split(',')[0]) * W / w0, float(p.split(',')[1]) * H / h0] for p in a.query.split(';')]
    tr, vis = run_cotracker(imgs, dev, a.grid, q)
    X, C = lift(pts, conf, tr, vis)
    good = conf > np.quantile(conf, 0.5)
    scene_scale = float(np.median(np.linalg.norm(pts[good] - np.median(pts[good], 0), axis=1)))
    res = estimate_gravity(X, C, times, scene_scale)
    cams = r['camera_poses']
    up_cam = -cams[:, :3, 1].mean(0)  # mean camera 'up' (OpenCV y down)
    if res.get('ok'):
        ghat = res['a'] / res['norm']
        cosup = float(np.dot(-ghat, up_cam / np.linalg.norm(up_cam)))
        print(json.dumps(dict(norm_a=res['norm'], g_over_a=G / res['norm'], ninl=res['ninl'], ntracks=res['ntracks'], ncand=res['ncand'],
                              scene_scale=scene_scale, cos_minus_g_vs_camup=cosup)), flush=True)
    else:
        print('NO_MOVING_TRACKS', res, flush=True)
    if a.out:
        np.savez_compressed(a.out, X=X, C=C, times=times, tracks=tr, vis=vis, cams=cams, scene_scale=scene_scale,
                            a=res.get('a', np.zeros(3)))


if __name__ == '__main__':
    main()
