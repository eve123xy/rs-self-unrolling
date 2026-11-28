"""Measure the RS bias gain B of a model: residual RS (unwarp with (1-alpha)*omega_true) -> model's omega error.
Fixed-point theory: omega_hat' = omega + B (omega - omega_hat)  =>  e' = -B e ; converges iff |B| < 1.
Uses TUM RS-VI GS cam0 + gyro with synthetic RS (line delay x mult).
usage: python rs_gain.py --seq data/tumrs/dataset-seq1 --model pi3 --mult 4 --out runs/gain_pi3.jsonl"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, os, sys, json, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from rs_eval import load_cam, load_gt, interp_pose, undist_maps, load_gyro
from rs_synth import rs_synth, LD
from unroll import unwarp_rot, omega_from_poses, to_t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--model', default='pi3')
    ap.add_argument('--mult', type=float, default=4); ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--hop', type=int, default=30); ap.add_argument('--alphas', default='0,0.25,0.5,0.75,1'); ap.add_argument('--out', required=True)
    ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args(); alphas = [float(x) for x in a.alphas.split(',')]
    cal = yaml.safe_load(open(a.calib)); gt_t, gt_p, gt_q = load_gt(a.seq); g_t, g_w = load_gyro(a.seq)
    t0, f0 = load_cam(a.seq, 'cam0'); maps = undist_maps(cal, 'cam0', None)
    c = cal['cam0']; fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); R_ci = np.array(c['T_cam_imu'])[:3, :3]
    ld = a.mult * LD; fo = open(a.out, 'a'); span = a.clip * a.stride
    for s0 in range(0, len(t0) - span, a.hop):
        idx = np.arange(s0, s0 + span, a.stride); ts = t0[idx]; tsec = ts * 1e-9
        gs = [cv2.remap(cv2.imread(f0[i], cv2.IMREAD_GRAYSCALE), maps[0], maps[1], cv2.INTER_LINEAR) for i in idx]
        wg = np.array([R_ci @ np.array([np.interp(t, g_t, g_w[:, k]) for k in range(3)]) for t in ts])
        rs = [rs_synth(x, K, w, ld) for x, w in zip(gs, wg)]
        rec = dict(s0=int(s0), model=a.model, mult=a.mult, omega_true=wg.tolist())
        for al in alphas:
            ims = [unwarp_rot(x, K, (1 - al) * w, ld) for x, w in zip(rs, wg)]
            C = run(a.model, torch.stack([to_t(x) for x in ims]))['c2w']
            rec[f'a{al:g}'] = np.array(omega_from_poses(C, tsec)).tolist()
        # also the plain-GS reference (no RS at all) to separate model noise / finite-difference smoothing
        C = run(a.model, torch.stack([to_t(x) for x in gs]))['c2w']; rec['gs'] = np.array(omega_from_poses(C, tsec)).tolist()
        print('RESULT done', s0, flush=True); fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
