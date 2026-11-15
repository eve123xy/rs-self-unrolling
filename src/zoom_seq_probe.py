"""Probe: does a zoom DURING a video (digital zoom = exact centre crop) make 3DFMs hallucinate camera motion?
Modes: none | abrupt (2nd half zoomed by k) | ramp (zoom 1->k linearly). Reports ATE (Sim3) and spurious motion along
the optical axis relative to GT. TUM std protocol frames (90 frames stride 3) or short clips.
usage: python zoom_seq_probe.py --model pi3 --k 2 --out runs/zoomseq_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', '.')
import argparse, os, sys, glob, json, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t
from std_eval import load_tum, evo_metrics


def zoom(im, k):
    if k <= 1.0001: return im
    h, w = im.shape[:2]; ch, cw = int(round(h / k)), int(round(w / k)); y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(im[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def unzoom(im, k, fill='reflect'):
    """exact inverse of a centre digital zoom by k: shrink by 1/k and place in the centre of the original canvas"""
    if k <= 1.0001: return im
    h, w = im.shape[:2]; sh, sw = int(round(h / k)), int(round(w / k)); small = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
    y0, x0 = (h - sh) // 2, (w - sw) // 2
    if fill == 'reflect':
        return cv2.copyMakeBorder(small, y0, h - sh - y0, x0, w - sw - x0, cv2.BORDER_REFLECT_101)
    out = np.zeros_like(im); out[y0:y0 + sh, x0:x0 + sw] = small; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='pi3'); ap.add_argument('--k', type=float, default=2.0)
    ap.add_argument('--n', type=int, default=32); ap.add_argument('--out', required=True)
    a = ap.parse_args(); fo = open(a.out, 'a')
    for sd in sorted(glob.glob(ROOT + '/data/tumrgbd/rgbd_dataset_freiburg*')):
        if not os.path.exists(os.path.join(sd, 'rgb.txt')): continue
        ims, ts, T, K = load_tum(sd, n=a.n)
        rec = dict(seq=os.path.basename(sd), model=a.model, k=a.k)
        for mode in ['none', 'abrupt', 'ramp', 'abrupt_oracle', 'ramp_oracle', 'abrupt_oracle_black']:
            n = len(ims); base = mode.split('_')[0]
            ks = [1.0] * n if base == 'none' else ([1.0] * (n // 2) + [a.k] * (n - n // 2) if base == 'abrupt' else list(np.linspace(1, a.k, n)))
            if 'oracle' in mode:  # un-zoom with the true zoom factors (upper bound for any zoom estimator)
                fill = 'black' if mode.endswith('black') else 'reflect'
                r = run(a.model, torch.stack([to_t(unzoom(zoom(x, k), k, fill)) for x, k in zip(ims, ks)]))
            else:
                r = run(a.model, torch.stack([to_t(zoom(x, k)) for x, k in zip(ims, ks)]))
            m = evo_metrics(r['c2w'], T, ts)
            # spurious forward motion: predicted displacement along camera z between first and last frame, scale-aligned to GT path length
            C = r['c2w']; L = np.linalg.norm(np.diff(C[:, :3, 3], axis=0), axis=1).sum() + 1e-9
            Lg = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()
            dz = (C[0, :3, :3].T @ (C[-1, :3, 3] - C[0, :3, 3]))[2] * Lg / L
            dzg = (T[0, :3, :3].T @ (T[-1, :3, 3] - T[0, :3, 3]))[2]
            m.update(dict(fwd_pred=float(dz), fwd_gt=float(dzg))); rec[mode] = m
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
