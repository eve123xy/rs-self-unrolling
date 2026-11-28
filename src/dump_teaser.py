"""Dump point clouds + poses for a teaser: one fast clip from TUM RS-VI, reconstructed from GS cam0, RS cam1, RS cam1 self-unrolled.
All three are Sim(3)-aligned to GT camera centres so they share a frame. Saves a compact npz (subsampled points + colours).
usage: python dump_teaser.py --seq data/tumrs/dataset-seq9 --s0 300 --model pi3 --out runs/teaser_seq9.npz"""
import os as _os; ROOT = _os.environ.get('RSU_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, sys, numpy as np, cv2, torch, yaml
sys.path.insert(0, ROOT + '/src')
from fm_models import run
from rs_eval import load_cam, load_gt, interp_pose, umeyama, undist_maps
from unroll import to_t, unwarp_rot, omega_from_poses, downscale


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--s0', type=int, default=300)
    ap.add_argument('--model', default='pi3'); ap.add_argument('--clip', type=int, default=16); ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--out', required=True); ap.add_argument('--calib', default=ROOT + '/data/tumrs/camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml')
    a = ap.parse_args(); cal = yaml.safe_load(open(a.calib)); gt_t, gt_p, gt_q = load_gt(a.seq)
    t0, f0 = load_cam(a.seq, 'cam0'); t1, f1 = load_cam(a.seq, 'cam1'); common = np.intersect1d(t0, t1)
    i0 = {t: i for i, t in enumerate(t0)}; i1 = {t: i for i, t in enumerate(t1)}
    ts = common[a.s0:a.s0 + a.clip * a.stride:a.stride]; tsec = ts * 1e-9
    ok, Rg, pg = interp_pose(gt_t, gt_p, gt_q, ts); assert ok.all()
    out = {}
    for name, cam, files, idx in [('gs', 'cam0', f0, i0), ('rs', 'cam1', f1, i1), ('ours', 'cam1', f1, i1)]:
        mp = undist_maps(cal, cam, None); c = cal[cam]; fx, fy, cx, cy = c['intrinsics']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        T_ci = np.array(c['T_cam_imu']); Ti = np.tile(np.eye(4), (len(ts), 1, 1)); Ti[:, :3, :3] = Rg; Ti[:, :3, 3] = pg; Tc = Ti @ np.linalg.inv(T_ci)
        ims = [cv2.cvtColor(cv2.remap(cv2.imread(files[idx[t]], cv2.IMREAD_GRAYSCALE), mp[0], mp[1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB) for t in ts]
        ims, K2, ld = downscale(ims, K, 29.4737e-6)
        r = run(a.model, torch.stack([to_t(x) for x in ims]))
        if name == 'ours':
            W = omega_from_poses(r['c2w'], tsec)
            ims = [unwarp_rot(x, K2, w, ld) for x, w in zip(ims, W)]
            r = run(a.model, torch.stack([to_t(x) for x in ims]))
        C = r['c2w']; lp = r['local_points']; conf = r['conf']
        s, R, t = umeyama(C[:, :3, 3], Tc[:, :3, 3])
        pw = np.einsum('nij,nhwj->nhwi', C[:, :3, :3], lp) + C[:, None, None, :3, 3]
        pw = (s * np.einsum('ij,nhwj->nhwi', R, pw)) + t
        n, h, w, _ = lp.shape
        col = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in ims])
        m = conf > np.quantile(conf, 0.3); P = pw[m]; Cc = col[m]
        sel = np.random.default_rng(0).choice(len(P), min(120000, len(P)), replace=False)
        cams = (s * np.einsum('ij,nj->ni', R, C[:, :3, 3])) + t
        out[name + '_pts'] = P[sel].astype(np.float32); out[name + '_col'] = Cc[sel].astype(np.uint8); out[name + '_cam'] = cams
        out['gt_cam'] = Tc[:, :3, 3]
        print(name, 'ATE', float(np.sqrt(((cams - Tc[:, :3, 3]) ** 2).sum(1).mean())), flush=True)
    np.savez_compressed(a.out, **out)


if __name__ == '__main__':
    main()
