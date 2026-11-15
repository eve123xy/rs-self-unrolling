"""Test-time scaling headroom on two-view pose benchmarks (MegaDepth-1500 / ScanNet-1500).
For each pair: candidates from input transforms with known geometric action -> relative pose (R,t_dir).
Saves per-pair candidate poses + GT; scoring done offline (single / fused / medoid / oracle AUC).
usage: python tts2view.py --bench megadepth|scannet --model pi3 --out runs/tts_md_pi3.npz [--limit N]"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import argparse, os, sys, glob, numpy as np, torch, cv2
sys.path.insert(0, ROOT + '/src')
from fm_models import run, focal_from_local

D = ROOT + '/data/megadepth1500'
F = np.diag([-1., 1., 1.])


def load_pairs(bench):
    pairs = []
    if bench == 'megadepth':
        for f in ['0015_0.1_0.3.npz', '0015_0.3_0.5.npz', '0022_0.1_0.3.npz', '0022_0.3_0.5.npz', '0022_0.5_0.7.npz']:
            d = np.load(os.path.join(D, f), allow_pickle=True)
            for (i, j), ov, _ in d['pair_infos']:
                pairs.append(dict(im0=os.path.join(D, 'testdata', 'megadepth_test_1500', d['image_paths'][i]), im1=os.path.join(D, 'testdata', 'megadepth_test_1500', d['image_paths'][j]),
                                  K0=d['intrinsics'][i], K1=d['intrinsics'][j], T0=d['poses'][i], T1=d['poses'][j]))
    else:
        import glob as g
        root = os.path.join(D, 'testdata', 'scannet_test_1500')
        idx = np.load(os.path.join(root, 'test.npz'), allow_pickle=True) if os.path.exists(os.path.join(root, 'test.npz')) else None
        raise NotImplementedError('scannet loader: fill after inspecting layout')
    return pairs


def prep(im, long_side, crop=None, flip=False):
    """returns tensor (3,H,W) in [0,1] with H,W multiples of 14"""
    if crop is not None:  # (fy0, fx0, frac)
        h, w = im.shape[:2]; fy, fx, fr = crop
        ch, cw = int(h * fr), int(w * fr); y0 = int((h - ch) * fy); x0 = int((w - cw) * fx)
        im = im[y0:y0 + ch, x0:x0 + cw]
    if flip: im = im[:, ::-1]
    h, w = im.shape[:2]; s = long_side / max(h, w)
    H = max(14, int(round(h * s / 14)) * 14); W = max(14, int(round(w * s / 14)) * 14)
    im = cv2.resize(np.ascontiguousarray(im), (W, H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im.astype(np.float32) / 255.).permute(2, 0, 1)


def same_size(a, b):
    H = min(a.shape[1], b.shape[1]); W = min(a.shape[2], b.shape[2])
    return a[:, :H, :W], b[:, :H, :W]


TRANSFORMS = [
    dict(name='id', ls=518), dict(name='swap', ls=518, swap=True), dict(name='hflip', ls=518, flip=True),
    dict(name='ls434', ls=434), dict(name='ls602', ls=602),
    dict(name='crop_tl', ls=518, crop=(0, 0, .85)), dict(name='crop_br', ls=518, crop=(1, 1, .85)),
    dict(name='crop_tr', ls=518, crop=(0, 1, .85)), dict(name='crop_bl', ls=518, crop=(1, 0, .85)),
    dict(name='hflip_swap', ls=518, flip=True, swap=True), dict(name='ls364', ls=364), dict(name='crop_c75', ls=518, crop=(.5, .5, .75)),
]


def verify(r, imgs, order01=True):
    """GT-free verifiers inside the candidate's own frame. Returns (geo_consistency, photo_ncc) averaged over both directions."""
    lp = r['local_points']; c2w = r['c2w']; N, H, W, _ = lp.shape
    im = imgs.permute(0, 2, 3, 1).cpu().numpy()
    out_g, out_p = [], []
    for a, b in [(0, 1), (1, 0)]:
        if r['K'] is not None: Kb = r['K'][b]
        else:
            fx, fy = focal_from_local(lp[b:b + 1]); Kb = np.array([[fx, 0, (W - 1) / 2], [0, fy, (H - 1) / 2], [0, 0, 1]])
        T = np.linalg.inv(c2w[b]) @ c2w[a]
        P = lp[a].reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
        z = P[:, 2]; ok = z > 1e-6
        u = Kb[0, 0] * P[:, 0] / np.maximum(z, 1e-6) + Kb[0, 2]; v = Kb[1, 1] * P[:, 1] / np.maximum(z, 1e-6) + Kb[1, 2]
        ok &= (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        if ok.sum() < 50: out_g.append(0.); out_p.append(-1.); continue
        ui = np.round(u[ok]).astype(int); vi = np.round(v[ok]).astype(int)
        zb = lp[b][vi, ui, 2]
        vis = z[ok] <= zb * 1.05  # not occluded in b
        cons = (np.abs(z[ok] - zb) / np.maximum(zb, 1e-6) < 0.05)
        out_g.append(float(cons.sum()) / (H * W))  # fraction of all pixels consistently co-visible
        ca = im[a].reshape(-1, 3)[ok][vis]; cb = im[b][vi[vis], ui[vis]]
        if len(ca) < 50: out_p.append(-1.); continue
        ca = ca - ca.mean(0); cb = cb - cb.mean(0)
        out_p.append(float((ca * cb).sum() / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8)))
    return float(np.mean(out_g)), float(np.mean(out_p))


def rel_from_c2w(c2w0, c2w1):
    """T_10 maps cam0 coords -> cam1 coords"""
    T = np.linalg.inv(c2w1) @ c2w0
    return T[:3, :3], T[:3, 3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bench', default='megadepth'); ap.add_argument('--model', default='pi3')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    pairs = load_pairs(a.bench)
    if a.limit: pairs = pairs[:a.limit]
    print('pairs', len(pairs), flush=True)
    Rc = np.zeros((len(pairs), len(TRANSFORMS), 3, 3)); tc = np.zeros((len(pairs), len(TRANSFORMS), 3))
    Rg = np.zeros((len(pairs), 3, 3)); tg = np.zeros((len(pairs), 3)); conf = np.zeros((len(pairs), len(TRANSFORMS))); vg = np.zeros_like(conf); vp = np.zeros_like(conf)
    for pi_, p in enumerate(pairs):
        im0 = cv2.imread(p['im0'])[:, :, ::-1]; im1 = cv2.imread(p['im1'])[:, :, ::-1]
        Tg = p['T1'] @ np.linalg.inv(p['T0'])  # world->cam poses: cam0 -> cam1
        Rg[pi_] = Tg[:3, :3]; tg[pi_] = Tg[:3, 3]
        for k, tr in enumerate(TRANSFORMS):
            x0 = prep(im0, tr['ls'], tr.get('crop'), tr.get('flip', False)); x1 = prep(im1, tr['ls'], tr.get('crop'), tr.get('flip', False))
            x0, x1 = same_size(x0, x1)
            imgs = torch.stack([x1, x0]) if tr.get('swap') else torch.stack([x0, x1])
            r = run(a.model, imgs)
            c2w = r['c2w']
            if tr.get('swap'): c2w = c2w[::-1]
            R, t = rel_from_c2w(c2w[0], c2w[1])
            if tr.get('flip'): R = F @ R @ F; t = F @ t
            Rc[pi_, k] = R; tc[pi_, k] = t; conf[pi_, k] = float(np.mean(r['conf'])); vg[pi_, k], vp[pi_, k] = verify(r, imgs)
        if pi_ % 50 == 0: print('done', pi_, flush=True)
    np.savez_compressed(a.out, R=Rc, t=tc, Rg=Rg, tg=tg, conf=conf, vg=vg, vp=vp, names=[t['name'] for t in TRANSFORMS])


if __name__ == '__main__':
    main()
