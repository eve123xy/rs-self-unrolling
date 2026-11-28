"""Self-distillation targets: frozen teacher (model + dense self-unrolling) on unlabeled RS video clips.
For each clip we store, on the STUDENT's raw-RS pixel grid (half resolution, float16):
  tgt_lp  = teacher's mid-exposure camera-frame point seen by each RS pixel (teacher point map sampled at the RS->GS mapped location)
  tgt_c2w = teacher's (unrolled) camera poses;  plus frame paths, K, line delay.
One npz per sequence (inode-frugal).
usage: python make_targets.py --seq data/tumtrain/rgbd_dataset_freiburg1_floor --delay 45e-6 --model pi3 --out data/distill/floor.npz"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, numpy as np, cv2, torch
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t, unwarp_rot, omega_from_poses, downscale
from std_eval import read_file_list, K_FR


def rs_to_gs_map(H, W, K, w, line_delay):
    """for every RS pixel: its location in the GS (mid-exposure) image, rotation-only"""
    Ki = np.linalg.inv(K); uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T
    rv = w[None, None, :] * ((vv - H / 2) * line_delay)[..., None]
    p = (d + np.cross(rv, d)) @ K.T
    return (p[..., 0] / p[..., 2]).astype(np.float32), (p[..., 1] / p[..., 2]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--delay', type=float, required=True)
    ap.add_argument('--model', default='pi3'); ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--hop', type=int, default=24); ap.add_argument('--maxclips', type=int, default=120); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rgb = read_file_list(os.path.join(a.seq, 'rgb.txt')); ts_all = np.array(sorted(rgb)); files = [os.path.join(a.seq, rgb[t][0]) for t in ts_all]
    fr = [k for k in K_FR if k in a.seq][0]; K, D = K_FR[fr]
    newK = K
    if D is not None: newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (640, 480), 0)
    load = lambda i: (cv2.undistort(cv2.imread(files[i])[:, :, ::-1], K, D, None, newK) if D is not None else cv2.imread(files[i])[:, :, ::-1])
    clips = []; span = a.clip * a.stride
    for s0 in range(0, len(files) - span - 2, a.hop):
        idx = np.arange(s0, s0 + span, a.stride); didx = np.sort(np.concatenate([idx, idx + 1])); ts = ts_all[didx]
        ims = [load(i) for i in didx]
        ims_d, Kd, ld = downscale(ims, newK, a.delay)
        r0 = run(a.model, torch.stack([to_t(x) for x in ims_d])); W = omega_from_poses(r0['c2w'], ts)
        r1 = run(a.model, torch.stack([to_t(unwarp_rot(x, Kd, w, ld), ) for x, w in zip(ims_d, W)]))
        sel = np.arange(0, len(didx), 2)
        lp = r1['local_points'][sel]; n, h, w_, _ = lp.shape
        H0, W0 = ims_d[0].shape[:2]
        sx = w_ / W0; sy = h / H0  # downscaled-image grid -> model output grid
        tgt = []
        for j, i in enumerate(sel):
            mx, my = rs_to_gs_map(H0, W0, Kd, W[i], ld)          # RS pixel -> GS location (downscaled image grid)
            mx = cv2.resize(mx, (w_, h), interpolation=cv2.INTER_LINEAR) * sx; my = cv2.resize(my, (w_, h), interpolation=cv2.INTER_LINEAR) * sy
            t = np.stack([cv2.remap(lp[j][..., c].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in range(3)], -1)
            tgt.append(cv2.resize(t, (w_ // 2, h // 2), interpolation=cv2.INTER_AREA))
        clips.append(dict(frames=[files[i] for i in didx[sel]], tgt_lp=np.stack(tgt).astype(np.float16), tgt_c2w=r1['c2w'][sel].astype(np.float32),
                          base_c2w=r0['c2w'][sel].astype(np.float32)))
        print('clip', len(clips), flush=True)
        if len(clips) >= a.maxclips: break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, frames=np.array([c['frames'] for c in clips]), tgt_lp=np.stack([c['tgt_lp'] for c in clips]),
                        tgt_c2w=np.stack([c['tgt_c2w'] for c in clips]), base_c2w=np.stack([c['base_c2w'] for c in clips]),
                        K=newK, delay=a.delay, undistort=int(D is not None), Kraw=K, D=(D if D is not None else np.zeros(5)))
    print('saved', a.out, len(clips), flush=True)


if __name__ == '__main__':
    main()
