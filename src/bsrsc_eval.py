"""BS-RSC (Cao et al., CVPR 2022): real beam-splitter RS/GS twin videos (1024x768, 25 fps, 50 frames, outdoor streets,
moving cars/people). No GT poses/intrinsics/line delay -> the reference is the SAME model run on the twin GS frames (GS
exposure = RS middle row). Fully calibration-free: K from the model's own point maps, omega from its own poses, delta by
consensus over a grid. Streams: raw RS (d0), self-unrolled RS (d>0, 1 iteration, dense velocity from all 50 frames),
DFRSC learned correction (optional). Evaluated on every 2nd frame (25 frames).
usage: python bsrsc_eval.py --model pi3 --split test --out runs/bsrsc_pi3.jsonl [--dfrsc 1]"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, glob, json, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run, focal_from_local
from unroll import self_unroll, to_t, scores
from scipy.spatial.transform import Rotation as Rot


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / max((Xc ** 2).sum() / len(X), 1e-12); return s, R, my - s * R @ mx


def compare(r, g):
    """r, g: model outputs (already restricted to eval frames) for RS-derived input and GS reference."""
    C, G = r['c2w'], g['c2w']; out = {}
    pg = G[:, :3, 3]; L = np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()
    s, R, t = umeyama(C[:, :3, 3], pg); Ca = (s * (R @ C[:, :3, 3].T)).T + t
    out['ate_rel'] = float(np.sqrt(((Ca - pg) ** 2).sum(1).mean()) / max(L, 1e-9)); out['path'] = float(L)
    e = []
    for i in range(len(C) - 1):
        Rp = C[i, :3, :3].T @ C[i + 1, :3, :3]; Rg = G[i, :3, :3].T @ G[i + 1, :3, :3]
        e.append(np.degrees(np.linalg.norm(Rot.from_matrix(Rp.T @ Rg).as_rotvec())))
    out['rpe_rot'] = float(np.mean(e))
    zr, zg = r['local_points'][..., 2], g['local_points'][..., 2]
    if zr.shape != zg.shape: zr = np.stack([cv2.resize(x, zg.shape[2:0:-1], interpolation=cv2.INTER_LINEAR) for x in zr])
    lo, hi = np.percentile(zg, 2), np.percentile(zg, 90)  # drop sky / far outliers of the reference
    m = (zg > lo) & (zg < hi) & (zr > 0)
    sc = np.median(zg[m]) / np.median(zr[m]); ar = np.abs(sc * zr[m] - zg[m]) / zg[m]
    out['absrel'] = float(ar.mean()); out['d1'] = float(np.mean(np.maximum(sc * zr[m] / zg[m], zg[m] / (sc * zr[m])) < 1.25))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='pi3'); ap.add_argument('--split', default='test')
    ap.add_argument('--root', default=ROOT + '/data/bsrsc'); ap.add_argument('--delays', default='0,10e-6,20e-6,30e-6,45e-6,60e-6')
    ap.add_argument('--dfrsc', type=int, default=0); ap.add_argument('--pre', default=''); ap.add_argument('--ref_model', default=''); ap.add_argument('--omega', default='model'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); delays = [float(x) for x in a.delays.split(',')]
    seqs = sorted(d for d in glob.glob(f'{a.root}/**/{a.split}/*', recursive=True) if os.path.isdir(os.path.join(d, 'RS')))
    done = set()
    if os.path.exists(a.out): done = {json.loads(l)['seq'] for l in open(a.out)}
    print('seqs', len(seqs), flush=True); fo = open(a.out, 'a')
    for sd in seqs:
        name = a.split + '/' + os.path.basename(sd)
        if name in done: continue
        fr = sorted(glob.glob(os.path.join(sd, 'RS', '*')))
        rs = [cv2.imread(f)[:, :, ::-1].copy() for f in fr]
        gs = [cv2.imread(os.path.join(sd, 'GS', os.path.basename(f)))[:, :, ::-1].copy() for f in fr]
        if a.pre == 'dfrsc':  # cascade: self-unrolling (residual delay grid) on top of the learned correction
            from dfrsc_wrap import correct
            rs = [correct(rs[max(i - 1, 0)], rs[i], rs[min(i + 1, len(rs) - 1)]) for i in range(len(rs))]
        n = len(rs); ts = np.arange(n) / 25.0; sel = np.arange(0, n, 2); H, W = rs[0].shape[:2]
        pick = lambda r: {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in r.items()}
        # intrinsics from the model's own RS prediction (no calibration): focal at network res -> native res
        r0 = run(a.model, torch.stack([to_t(x) for x in rs])); fx, fy = focal_from_local(r0['local_points'])
        sn = W / r0['local_points'].shape[2]; K = np.array([[fx * sn, 0, (W - 1) / 2], [0, fy * sn, (H - 1) / 2], [0, 0, 1]])
        # every stream (incl. the GS reference) goes through the same resize path as self_unroll
        same = lambda ims, mdl=a.model: pick(self_unroll(mdl, ims, K, ts, 0.0, iters=0, full=True)[0])
        g = same(gs, a.ref_model or a.model)  # reference: GS output of ref_model (default: the evaluated model)
        rec = dict(seq=name, model=a.model, n=len(sel), f=float(K[0, 0]), pre=a.pre, omega=a.omega)
        for dl in delays:
            R = self_unroll(a.model, rs, K, ts, dl, iters=(0 if dl == 0 else 1), full=True, omega_src=a.omega)
            rr = pick(R[-1]); m = compare(rr, g); m.update(scores(rr, ts[sel])); rec[f'd{dl:g}'] = m
        if a.dfrsc:
            from dfrsc_wrap import correct
            cor = [correct(rs[max(i - 1, 0)], rs[i], rs[min(i + 1, n - 1)]) for i in range(n)]
            rd = same(cor); m = compare(rd, g); m.update(scores(rd, ts[sel])); rec['dfrsc'] = m
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
