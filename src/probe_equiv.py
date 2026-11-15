"""Equivariance probes for feed-forward 3D models (no GT needed).
For transform g on the input frames, a geometrically-correct model satisfies f(g.x) = g.f(x).
We report depth inconsistency (abs-rel after per-sequence median scale alignment) and focal ratio.
usage: python probe_equiv.py --video X [--maxf 16] [--model pi3|pi3x|vggt]
"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import argparse, sys, json, numpy as np, torch, cv2
sys.path.insert(0, ROOT + '/src')
from gfit import load_frames, to_tensor, run_pi3


def depth_focal(lp):
    """lp: (N,H,W,3) local points in cam frame -> depth (N,H,W), focal estimate (fx)"""
    N, H, W, _ = lp.shape
    z = lp[..., 2]
    u = np.arange(W)[None, None, :] - (W - 1) / 2
    X = lp[..., 0]
    m = (z > 1e-6) & (np.abs(X) > 1e-6) & (np.abs(u) > W * 0.1)
    fx = np.median((u * z / X)[m])
    return z, float(fx)


def absrel_aligned(a, b, m=None):
    if m is None: m = (a > 0) & (b > 0)
    s = np.median(a[m]) / np.median(b[m])
    return float(np.mean(np.abs(b[m] * s - a[m]) / a[m]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--video', required=True); ap.add_argument('--maxf', type=int, default=16)
    ap.add_argument('--model', default='pi3'); ap.add_argument('--t0', type=float, default=0); ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--stride_s', type=float, default=None)
    a = ap.parse_args()
    ims, times, fps = load_frames(a.video, a.t0, a.t1, a.maxf)
    imgs, (H, W) = to_tensor(ims)
    if H != W:  # make square so rot90 keeps shape
        S = min(H, W) // 14 * 14; y0 = (H - S) // 2; x0 = (W - S) // 2
        imgs = imgs[:, :, y0:y0 + S, x0:x0 + S]; H = W = S
    base = run_pi3(imgs, 'cuda', a.model)
    z0, f0 = depth_focal(base['local_points'])
    out = dict(video=a.video, model=a.model, N=len(ims), res=H, f_base=f0)
    # rotations / flip
    for name, fwd, inv in [
        ('rot90', lambda x: torch.rot90(x, 1, (2, 3)), lambda d: np.rot90(d, -1, (1, 2))),
        ('rot180', lambda x: torch.rot90(x, 2, (2, 3)), lambda d: np.rot90(d, -2, (1, 2))),
        ('hflip', lambda x: torch.flip(x, (3,)), lambda d: d[:, :, ::-1]),
        ('vflip', lambda x: torch.flip(x, (2,)), lambda d: d[:, ::-1, :]),
    ]:
        r = run_pi3(fwd(imgs).contiguous(), 'cuda', a.model)
        z, f = depth_focal(r['local_points'])
        out[name] = dict(absrel=absrel_aligned(z0, np.ascontiguousarray(inv(z))), focal_ratio=f / f0)
    # crop-zoom: center crop by k, resize back -> same depth in region, focal * k
    for k in [1.5, 2.0, 3.0]:
        c = int(round(H / k / 2)); yc = H // 2
        crop = imgs[:, :, yc - c:yc + c, yc - c:yc + c]
        crop = torch.nn.functional.interpolate(crop, size=(H, W), mode='bilinear', align_corners=False)
        r = run_pi3(crop.contiguous(), 'cuda', a.model)
        z, f = depth_focal(r['local_points'])
        zr = z0[:, yc - c:yc + c, yc - c:yc + c]
        zz = np.stack([cv2.resize(zi, (zr.shape[2], zr.shape[1]), interpolation=cv2.INTER_AREA) for zi in z])
        out[f'zoom{k}'] = dict(absrel=absrel_aligned(zr, zz), focal_ratio=f / f0, focal_ratio_expected=k)
    # frame-subset consistency: depth of frame 0 when processed with half the frames
    r = run_pi3(imgs[::2].contiguous(), 'cuda', a.model)
    z, f = depth_focal(r['local_points'])
    out['subset_half'] = dict(absrel=absrel_aligned(z0[::2], z))
    print('RESULT ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
