"""Per-camera self-distillation targets on TUM RS-VI cam1 (RS, fisheye-equidistant, line delay 29.47us). Same target format as
make_targets.py (teacher = frozen model + dense self-unrolling; targets on the raw RS pixel grid), plus fisheye calib so the
student loader can undistort identically.
usage: python make_targets_rsvi.py --seq data/tumrs/dataset-seq1 --model pi3 --out data/distill_rsvi/seq1.npz"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from unroll import to_t, unwarp_rot, omega_from_poses, downscale
from rs_eval import load_cam, undist_maps
from make_targets import rs_to_gs_map

LD = 29.4737e-6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--hop', type=int, default=20)
    ap.add_argument('--maxclips', type=int, default=150); ap.add_argument('--out', required=True)
    ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args(); cal = yaml.safe_load(open(a.calib)); c = cal['cam1']
    fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); D = np.array(c['distortion_coeffs'])
    maps = undist_maps(cal, 'cam1', None)
    t1, f1 = load_cam(a.seq, 'cam1'); tsec = t1 * 1e-9
    load = lambda i: cv2.cvtColor(cv2.remap(cv2.imread(f1[i], cv2.IMREAD_GRAYSCALE), maps[0], maps[1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    clips = []; span = a.clip * a.stride
    for s0 in range(0, len(f1) - span - 2, a.hop):
        idx = np.arange(s0, s0 + span, a.stride); didx = np.sort(np.concatenate([idx, idx + 1])); ts = tsec[didx]
        ims_d, Kd, ld = downscale([load(i) for i in didx], K, LD)
        r0 = run(a.model, torch.stack([to_t(x) for x in ims_d])); W = omega_from_poses(r0['c2w'], ts)
        r1 = run(a.model, torch.stack([to_t(unwarp_rot(x, Kd, w, ld)) for x, w in zip(ims_d, W)]))
        sel = np.arange(0, len(didx), 2); lp = r1['local_points'][sel]; n, h, w_, _ = lp.shape
        H0, W0 = ims_d[0].shape[:2]; sx, sy = w_ / W0, h / H0; tgt = []
        for j, i in enumerate(sel):
            mx, my = rs_to_gs_map(H0, W0, Kd, W[i], ld)
            mx = cv2.resize(mx, (w_, h), interpolation=cv2.INTER_LINEAR) * sx; my = cv2.resize(my, (w_, h), interpolation=cv2.INTER_LINEAR) * sy
            t = np.stack([cv2.remap(lp[j][..., ch].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for ch in range(3)], -1)
            tgt.append(cv2.resize(t, (w_ // 2, h // 2), interpolation=cv2.INTER_AREA))
        clips.append(dict(frames=[f1[i] for i in didx[sel]], tgt_lp=np.stack(tgt).astype(np.float16), tgt_c2w=r1['c2w'][sel].astype(np.float32)))
        print('clip', len(clips), flush=True)
        if len(clips) >= a.maxclips: break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, frames=np.array([c['frames'] for c in clips]), tgt_lp=np.stack([c['tgt_lp'] for c in clips]),
                        tgt_c2w=np.stack([c['tgt_c2w'] for c in clips]), K=K, delay=LD, undistort=2, Kraw=K, D=D, gray=1)
    print('saved', a.out, len(clips), flush=True)


if __name__ == '__main__':
    main()
