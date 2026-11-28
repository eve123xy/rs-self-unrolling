"""Controlled geometry study: synthetic rolling shutter on Sintel (GS renders with exact depth & poses).
RS synthesised by rotation-only per-row warp driven by GT angular velocity (readout = mult x 30 ms at 24 fps clip timing).
Evaluates GS / RS / RS+self-unroll: depth AbsRel & delta<1.25 (per-sequence median scale), and ATE (Sim3).
usage: python sintel_rs.py --model pi3 --mults 1,2 --out runs/sintelrs_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t, unwarp_rot, omega_from_poses, downscale
from rs_synth import rs_synth
from std_eval import load_sintel, SINTEL_SEQS, evo_metrics
from scipy.spatial.transform import Rotation as Rot


def read_dpt(f):
    with open(f, 'rb') as fh:
        np.fromfile(fh, dtype=np.float32, count=1); w = int(np.fromfile(fh, dtype=np.int32, count=1)[0]); h = int(np.fromfile(fh, dtype=np.int32, count=1)[0])
        return np.fromfile(fh, dtype=np.float32, count=w * h).reshape(h, w)


def depth_metrics(pred, gt):
    P = []; G = []
    for p, g in zip(pred, gt):
        p = cv2.resize(p.astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
        m = (g > 1e-3) & (g < 70) & (p > 1e-6); P.append(p[m]); G.append(g[m])
    P = np.concatenate(P); G = np.concatenate(G); P = P * np.median(G) / np.median(P)
    return dict(absrel=float(np.mean(np.abs(P - G) / G)), d125=float(np.mean(np.maximum(P / G, G / P) < 1.25)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='pi3'); ap.add_argument('--mults', default='1,2'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); mults = [float(x) for x in a.mults.split(',')]
    fo = open(a.out, 'a'); D = ROOT + '/data/sintel/training'
    for q in SINTEL_SEQS:
        sd = f'{D}/final/{q}'
        if not os.path.isdir(sd): continue
        ims, ts, T, K = load_sintel(sd)
        gtd = [read_dpt(f) for f in sorted(__import__('glob').glob(f'{D}/depth/{q}/*.dpt'))]
        H = ims[0].shape[0]
        # GT angular velocity (camera frame) per frame
        wg = omega_from_poses(T, ts)
        rec = dict(seq=q, model=a.model, angspeed=float(np.degrees(np.median([np.linalg.norm(w) for w in wg]))))
        def evalr(images):
            r = run(a.model, torch.stack([to_t(x) for x in images]))
            m = evo_metrics(r['c2w'], T, ts); m.update(depth_metrics(r['local_points'][..., 2], gtd)); return m, r
        rec['GS'], _ = evalr(ims)
        for mu in mults:
            ld = mu * 0.030 / H  # readout mult x 30 ms
            rs = [rs_synth(x, K, w, ld) for x, w in zip(ims, wg)]
            m, r = evalr(rs); rec[f'RSx{mu:g}'] = m
            W = omega_from_poses(r['c2w'], ts)
            m, _ = evalr([unwarp_rot(x, K, w, ld) for x, w in zip(rs, W)]); rec[f'RSx{mu:g}_self'] = m
            m, _ = evalr([unwarp_rot(x, K, w, ld) for x, w in zip(rs, wg)]); rec[f'RSx{mu:g}_oracle'] = m
        print('RESULT ' + json.dumps(rec), flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
